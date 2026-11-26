"""CPU-only checks for the existing research namespace and explicit run config."""
from pathlib import Path
import argparse
import inspect
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def native_probe(paths, modules, output):
    """This function runs inside ds41_namespace, with no model or GPU call."""
    import importlib
    import json
    import os
    import sys
    from pathlib import Path
    result = {'identity': {'uid': os.getuid(), 'user': os.environ.get('USER'),
                           'python': sys.executable,
                           'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')},
              'paths': [], 'imports': []}
    for name in modules:
        try:
            module = importlib.import_module(name)
            result['imports'].append({'name': name, 'status': 'pass',
                                      'version': getattr(module, '__version__', None)})
        except Exception as error:
            result['imports'].append({'name': name, 'status': 'fail',
                                      'error_type': type(error).__name__})
    for name in paths:
        path = Path(name)
        item = {'path': name, 'exists': path.exists(), 'accessible': False,
                'loadable': 'untested', 'executable': 'untested'}
        try:
            sample = path
            if path.is_dir():
                sample = next((p for p in path.iterdir() if p.is_file()), None)
                item['accessible'] = os.access(path, os.R_OK | os.X_OK)
            if sample is not None:
                with sample.open('rb') as stream:
                    stream.read(1)
                item.update(accessible=True, sampled_file=str(sample))
            if path.exists():
                item['read_only'] = bool(os.statvfs(path).f_flag & os.ST_RDONLY)
        except OSError as error:
            item['error_type'] = type(error).__name__
        result['paths'].append(item)
    # Exercise the interpreter without allocating CUDA memory or loading weights.
    result['cpu_execution'] = sum(range(1024)) == 523776
    Path(output).write_text(json.dumps(result) + '\n')


def source_version():
    from rsi_ml.native_execution import source_revision
    def git(*args):
        result = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    revision = source_revision(ROOT)
    return {'host_commit': revision, 'host_changes': git('status', '--short', '--', '.') if revision else None,
            'host_source': str(ROOT), 'python': sys.version.split()[0]}


def check(config_path, workspace, *, native=False, modules=()):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    workspace = Path(workspace).resolve()
    report = {'status': 'untested', 'checks': [], 'versions': source_version(),
              'workspace': str(workspace), 'identity': {'scope': 'host', 'uid': os.getuid()},
              'blockers': [], 'untested': [], 'checked_epoch': time.time(),
              'model_calls': False, 'gpu_work': False}

    def add(name, status, evidence, reason):
        report['checks'].append({'name': name, 'status': status, 'evidence': evidence, 'reason': reason})
        if status == 'fail':
            report['blockers'].append(name)
        elif status == 'untested':
            report['untested'].append(name)

    def path(value):
        value = Path(value)
        return value.resolve() if value.is_absolute() else (config_path.parent / value).resolve()

    task = config.get('task', {})
    add('task_rules_metrics', 'pass' if task.get('rules') and task.get('metrics') else 'fail',
        str(config_path), 'Freeze task rules and metrics before running research.')
    budget = config.get('budget', {})
    for name in ('deadline_epoch', 'model_requests', 'request_bytes', 'max_output_tokens'):
        value = budget.get(name)
        good = (name in ('model_requests','request_bytes') and value is None) or (isinstance(value, (int, float)) and not isinstance(value, bool)
                and value > (time.time() if name == 'deadline_epoch' else 0))
        add('budget.' + name, 'pass' if good else 'fail', value,
            'Explicit new authorization is required; old task budgets are not reused.')
    gpu_seconds = budget.get('gpu_seconds')
    gpu_binding = config.get('mcp', {}).get('binding', {})
    gpu_bound = (gpu_seconds == 0 or (type(gpu_seconds) is int and
        gpu_seconds > 0 and gpu_binding.get('gpu_seconds_budget') == gpu_seconds and gpu_binding.get('gpu_mib',0) > 0))
    if gpu_seconds == 0 and gpu_binding.get('gpu_mib',0) and gpu_binding.get('gpu_seconds_budget') != 0:
        gpu_bound = False
    add('budget.gpu_seconds', 'pass' if gpu_bound else 'fail',gpu_seconds,
        'Nonzero GPU job-wall budget uses one group ledger and per-line allocations; accelerator execution is tested separately.')
    host_env_ref = config.get('mcp', {}).get('host_environment_file')
    if type(gpu_seconds) is int and gpu_seconds > 0 and host_env_ref:
        env_file = path(host_env_ref)
        if not env_file.is_file():
            add('host_environment_file', 'fail', str(env_file),
                'Configured MCP Host environment file must exist before launch.')
        else:
            env_data = json.loads(env_file.read_text())
            policy_ref = str(env_data.get('RSI_GPU_POOL_POLICY') or '').strip()
            if policy_ref:
                policy_path = path(policy_ref)
                policy_ok = False
                if policy_path.is_file():
                    try:
                        parsed = json.loads(policy_path.read_text())
                        policy_ok = isinstance(parsed, dict) and isinstance(parsed.get('hosts'), dict)
                    except (OSError, ValueError, TypeError):
                        policy_ok = False
                add('gpu_pool_policy', 'pass' if policy_ok else 'fail', str(policy_path),
                    'Configured dynamic GPU pool policy file must exist and declare a hosts map.')
            raw_pools = env_data.get('RSI_GPU_REMOTE_POOLS')
            pools = json.loads(raw_pools) if isinstance(raw_pools, str) and raw_pools else (raw_pools if isinstance(raw_pools, dict) else {})
            active_hosts = gpu_binding.get('gpu_hosts') or ([gpu_binding['gpu_host']] if gpu_binding.get('gpu_host') else None)
            runtime_targets = []
            if pools:
                for label, pool in pools.items():
                    if active_hosts and label not in active_hosts:
                        continue
                    if not isinstance(pool, dict):
                        continue
                    local_dir = Path(pool['local_base']) if pool.get('local_base') else None
                    if local_dir and local_dir.is_dir():
                        runtime_targets.append((label, local_dir))
                    else:
                        add('gpu_runtime_sync:' + label, 'untested', pool.get('base'),
                            'Remote-only GPU runtime directory is not locally mounted; verify remote deployment separately.')
            elif env_data.get('RSI_REMOTE_LOCAL_BASE') and Path(env_data['RSI_REMOTE_LOCAL_BASE']).is_dir():
                runtime_targets.append((env_data.get('RSI_GPU_REMOTE_LABEL', 'gpu52'), Path(env_data['RSI_REMOTE_LOCAL_BASE'])))
            for label, local_dir in runtime_targets:
                for script_name in ('gpu52_job.py', 'namespace.py'):
                    deployed = local_dir / script_name
                    canonical = ROOT / 'remote-runtime' / script_name
                    if deployed.is_file() and canonical.is_file():
                        synced = deployed.read_bytes() == canonical.read_bytes()
                        add(f'gpu_runtime_sync:{label}:{script_name}', 'pass' if synced else 'fail', str(deployed),
                            'Locally visible GPU runtime script must match host_source/remote-runtime.')
    if config.get('backend') == 'native':
        import math
        usd = budget.get('api_usd_limit')
        usd_ok = usd is None or (type(usd) in (int, float) and math.isfinite(usd) and usd >= 0)
        add('budget.api_usd_limit', 'pass' if usd_ok else 'fail', usd,
            'An omitted dollar limit means time-only admission; declared limits must be finite and nonnegative.')
        model_name = config.get('model', {}).get('name')
        price = (config.get('api_pricing') or {}).get(model_name) if model_name else None
        price_ok = (isinstance(price, dict) and bool(price.get('source')) and
            price.get('usage_semantics') in ('uncached_input_plus_cache_fields', 'total_tokens') and
            all(type(price.get(k)) in (int, float) and math.isfinite(price[k]) and price[k] >= 0
                for k in ('input_usd_per_million', 'output_usd_per_million')) and
            all(type(price.get(k)) is int and price[k] > 0 for k in ('max_input_tokens', 'max_output_tokens')) and
            (not isinstance(budget.get('max_output_tokens'), int) or price['max_output_tokens'] >= budget['max_output_tokens']))
        add('api_pricing', 'pass' if price_ok or usd is None else 'fail', model_name,
            'Pricing is required for dollar admission; time-only runs retain usage without inventing missing prices.')
        reserve = config.get('closeout', {})
        if usd is not None and config.get('condition') == 'D' and reserve.get('model_requests', 0):
            reserve_usd = reserve.get('api_usd')
            reserve_ok = (usd_ok and type(reserve_usd) in (int, float) and
                          math.isfinite(reserve_usd) and 0 <= reserve_usd <= usd)
            add('closeout.api_usd', 'pass' if reserve_ok else 'fail', reserve_usd,
                'Director closeout requests require an API dollar reserve within budget.api_usd_limit.')
    settings = config.get('native', {})
    host = settings.get('host_source')
    add('host_source', 'pass' if host and path(host) == ROOT else 'fail', host,
        'Check the exact Host source used by the run, including local changes.')
    inputs = config.get('inputs', {})
    required = [inputs.get('p_path'), inputs.get('m_path'), task.get('startpoint')]
    mappings = [item for item in settings.get('readonly_paths', []) if isinstance(item, dict)]
    paths = [path(p) for p in [*required, *inputs.get('history_paths', []),
        *[item.get('source') if isinstance(item, dict) else item
          for item in settings.get('readonly_paths', [])]] if p]
    native_paths = list(dict.fromkeys([*paths,
        *[Path(item['target']).absolute() for item in mappings]]))
    add('input_bindings', 'pass' if all(required) else 'fail', None,
        'Bind P, M and the startpoint explicitly; history is supplied equally to S/I/D.')
    for p in dict.fromkeys(paths):
        add('exists:' + str(p), 'pass' if p.exists() else 'fail', str(p),
            'Host existence only; access is checked in the native namespace below.')
    executable = settings.get('python')
    python = (Path(executable) if Path(executable).is_absolute() else config_path.parent / executable).absolute() if executable else None
    add('native_python', 'pass' if python and os.access(python, os.X_OK) else 'fail',
        str(python) if python else None, 'The configured interpreter must be executable.')
    executor = settings.get('executor', 'claude')
    cli = settings.get(executor) or (executable if executor == 'thin_loop' else None)
    add('native_cli', 'pass' if cli and os.access(path(cli), os.X_OK) else 'fail',
        cli, 'Executable presence does not test model routing or authentication.')
    probe_blockers = [name for name in report['blockers'] if name in
                      ('input_bindings', 'host_source', 'native_python', 'native_cli')
                      or name.startswith('exists:')]
    if native and not probe_blockers:
        if not (workspace / 'control').is_dir():
            add('namespace', 'fail', str(workspace), 'Use a new, prepared task workspace with control/.')
        else:
            sys.path.insert(0, str(ROOT / 'control/housing-v3-ds41-20261023'))
            import ds41_runtime
            # Match the configured runtime, without changing global module constants.
            evidence = workspace / 'artifacts' / ('preflight-' + str(time.time_ns()))
            output = workspace / 'artifacts' / (evidence.name + '.json')
            code = inspect.getsource(native_probe) + '\nnative_probe(' + ','.join(
                [repr([str(p) for p in native_paths]), repr(list(modules)), repr(str(output))]) + ')'
            try:
                result = ds41_runtime.run_turn(workspace, evidence, 'CPU-only preflight',
                    'preflight-no-model', False, time.time() + 30, threads=1, memory_gib=4,
                    readonly_extra=[*paths, *mappings, *([python.parent.parent] if python.parent.name == 'bin' else [])],
                    command_override=[str(python), '-c', code],
                    execution={'native': settings,
                               'cli': {'model': config.get('model', {}).get('name', 'preflight-no-model')}})
                observed = json.loads(output.read_text()) if output.is_file() else {}
                ok = result['exit_code'] == 0 and observed.get('cpu_execution') is True
                add('namespace', 'pass' if ok else 'fail', str(evidence / 'RESULT.json'),
                    'Actual CPU namespace execution; no model or GPU work.')
                if observed:
                    report['identity'] = {'scope': 'research_namespace', **observed['identity']}
                    for item in observed['paths']:
                        good = item['exists'] and item['accessible'] and item.get('read_only') is True
                        add('access:' + item['path'], 'pass' if good else 'fail', item,
                            'Sampled read-only access; this is not a model load or full dataset validation.')
                    for item in observed['imports']:
                        add('import:' + item['name'], item['status'], item, 'Import in the configured researcher Python.')
            except Exception as error:
                add('namespace', 'fail', {'error_type': type(error).__name__},
                    'Native CPU probe failed; inspect the local evidence directory.')
    else:
        add('namespace', 'untested', None, 'Use --native-probe after fixing configuration blockers.')
    mid_cfg = config.get('mid_submissions')
    if isinstance(mid_cfg, dict) and mid_cfg.get('enabled'):
        comp = mid_cfg.get('competition') or gpu_binding.get('competition')
        reserve = mid_cfg.get('reserve_final', 1)
        mode = mid_cfg.get('mode', 'dynamic')
        mid_ok = bool(comp) and mode in ('dynamic', 'fixed') and type(reserve) is int and reserve >= 1
        add('mid_submissions', 'pass' if mid_ok else 'fail',
            {'competition': comp, 'mode': mode, 'reserve_final': reserve},
            'Dynamic MID publishing requires a target competition, valid mode, and reserve_final >= 1.')
    add('model_backend', 'untested', None, 'No model call: routing, authentication and delivery remain untested.')
    add('asset_load_execution', 'untested', None, 'No weight loading, inference, training or GPU execution in this check.')
    report['status'] = 'blocked' if report['blockers'] else 'untested' if report['untested'] else 'ready'
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', type=Path, required=True, help='Architecture CONFIG.json v1')
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--native-probe', action='store_true', help='Run one bounded CPU command in the existing namespace')
    parser.add_argument('--import', dest='modules', action='append', default=[])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    result = check(args.preflight, args.workspace, native=args.native_probe, modules=args.modules)
    if args.output:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False))
    return 1 if result['status'] == 'blocked' else 0
