"""Public request adapter for the existing native Host runtime.

The dated runtime remains the single CLI/namespace lifecycle implementation.
Callers own research instructions, schemas and any cross-session budget gateway.
"""
from contextlib import contextmanager
import argparse
import json
import os
from pathlib import Path
import signal
import shlex
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / 'control/housing-v3-ds41-20261023'


def source_revision(source=None):
    source = Path(source or ROOT).resolve()
    if not (source / 'pyproject.toml').is_file():
        return None
    tracked = subprocess.run(['git', '-C', str(source), 'ls-files', '--error-unmatch', '--', 'pyproject.toml'],
                             capture_output=True, text=True)
    if tracked.returncode:
        return None
    result = subprocess.run(['git', '-C', str(source), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def candidate_gains(receipt, manifest):
    from rsi_ml.candidate_evaluation import gain_report
    return gain_report(receipt, manifest)


def read(path):
    return json.loads(Path(path).read_text())


def decode_native_object(text):
    lines=text.strip().splitlines()
    if len(lines)>2 and lines[0].lower() in ('```','```json') and lines[-1]=='```':
        text='\n'.join(lines[1:-1])
    value=json.loads(text)
    if not isinstance(value,dict):raise ValueError('Expected a JSON object')
    return value


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def terminate_tree(pid):
    """Stop only this owned process and its observed local descendants."""
    parents = {}
    for path in Path('/proc').glob('[0-9]*/status'):
        try:
            parent = next(line for line in path.read_text().splitlines() if line.startswith('PPid:'))
            parents[int(path.parent.name)] = int(parent.split()[1])
        except (OSError, StopIteration, ValueError):
            continue
    owned = {pid}
    while True:
        expanded = owned | {child for child, parent in parents.items() if parent in owned}
        if expanded == owned:
            break
        owned = expanded
    for sig in (signal.SIGTERM, signal.SIGKILL):
        # Children can have their own process groups; ancestry still binds them.
        for child in sorted(owned - {pid}, reverse=True) + [pid]:
            try:
                os.kill(child, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            time.sleep(.15)


def build_cli(request, settings):
    executor = request['native'].get('executor', 'claude')
    if executor == 'codex':
        return build_codex_cli(request)
    if executor == 'thin_loop':
        return build_thin_loop_cli(request)
    cli, mcp = request['cli'], request.get('mcp', {})
    allowed = cli.get('allowed_tools', cli.get('tools', 'Read,Edit,Bash'))
    required = list(mcp.get('required_servers', []))
    if required:
        path = Path(mcp['config_path'])
        configured = set(read(path).get('mcpServers', {}))
        if not set(required) <= configured:
            raise ValueError('Required MCP server is absent from the explicit configuration')
    for name in required:
        allowed += ',mcp__' + name + '__*'
    argv = [request['native']['claude'], '--bare', '--setting-sources', '', '--strict-mcp-config',
            '--mcp-config', mcp.get('config_path', '{"mcpServers":{}}'),
            '--settings', str(settings), '--model', cli['model'], '--permission-mode', 'dontAsk',
            '--tools', cli.get('tools', 'Read,Edit,Bash'), '--allowedTools', allowed,
            '--disallowedTools', cli.get('disallowed_tools', 'Agent,Task,TeamCreate,TeamDelete,SendMessage')]
    max_turns = cli.get('max_turns', 48)
    if max_turns is not None:
        argv += ['--max-turns', str(max_turns)]
    argv += ['--output-format', 'stream-json', '--verbose',
             '--resume' if request.get('resume') else '--session-id', request['session'], '-p']
    if cli.get('json_schema'):
        argv += ['--json-schema', json.dumps(cli['json_schema'])]
    for path in request.get('readonly', []):
        argv += ['--add-dir', str(path['target'] if isinstance(path, dict) else path)]
    return argv


DEFAULT_CODEX_CONTEXT_WINDOW = 872000
DEFAULT_CODEX_AUTO_COMPACT_LIMIT = 750000


def build_codex_cli(request):
    """Reuse the native Responses provider/MCP contract from codex_bridge.

    The CLI home belongs to this workspace. In gateway mode only a local gateway
    marker enters its namespace; in explicit chatgpt subscription mode the user's
    auth.json is bind-mounted read-only inside the ephemeral namespace and routed
    through the dedicated OpenAI proxy.
    """
    work = Path(request['workspace'])
    home = work / '.agent-home'
    home.mkdir(exist_ok=True)
    cli = request['cli']
    native = request.get('native', {})
    auth_mode = cli.get('auth_mode') or native.get('codex_auth_mode') or 'gateway'
    if auth_mode not in ('gateway', 'chatgpt'):
        raise ValueError('Unsupported codex auth_mode: ' + str(auth_mode))
    reasoning_effort = cli.get('reasoning_effort') or native.get('codex_reasoning_effort') or 'high'
    raw_window = cli.get('model_context_window') or native.get('codex_context_window')
    ctx_window = int(raw_window) if raw_window else DEFAULT_CODEX_CONTEXT_WINDOW
    raw_compact = cli.get('model_auto_compact_token_limit') or native.get('codex_auto_compact_token_limit')
    if raw_compact:
        auto_compact = int(raw_compact)
    elif ctx_window >= DEFAULT_CODEX_CONTEXT_WINDOW:
        auto_compact = DEFAULT_CODEX_AUTO_COMPACT_LIMIT
    else:
        auto_compact = max(1, int(ctx_window * 0.85))
    def _flag_on(v):
        return v if isinstance(v, bool) else (bool(v) if isinstance(v, (int, float)) else str(v or '').strip().lower() in ('1', 'true', 'yes', 'on'))
    def _net_blocked(layer):
        if _flag_on(layer.get('offline')) or _flag_on(layer.get('network_disabled')):
            return True
        net = layer.get('network')
        return net is False or net == 0 or (isinstance(net, str) and net.strip().lower() in ('none', 'off', 'disabled', 'offline', 'isolated', 'false', '0'))
    def _empty_public_hosts(layer):
        if 'public_hosts' not in layer:
            return False
        ph = layer.get('public_hosts')
        if isinstance(ph, (list, tuple, set)):
            return not any(str(h or '').strip() for h in ph)
        return not (str(ph).strip() if isinstance(ph, str) else bool(ph))
    offline = any(_net_blocked(layer) or _empty_public_hosts(layer) for layer in (request, native, cli))
    raw_ws = next((c for c in (cli.get('web_search'), native.get('codex_web_search'),
                               native.get('web_search'), request.get('web_search')) if c is not None), None)
    if raw_ws is None:
        env_ws = os.environ.get('RSI_CODEX_WEB_SEARCH')
        if env_ws is not None and env_ws.strip() != '':
            raw_ws = env_ws
    if auth_mode != 'chatgpt' or offline:
        web_search = 'disabled'
    elif raw_ws is None:
        web_search = 'live'
    else:
        if not isinstance(raw_ws, str):
            raise ValueError('Unsupported codex web_search value')
        web_search = raw_ws.strip().lower()
        if web_search not in ('disabled', 'live', 'cached'):
            raise ValueError('Unsupported codex web_search: ' + web_search)
    values = {'model': cli['model'],
        'model_provider': 'openai' if auth_mode == 'chatgpt' else 'rsi-task',
        'model_reasoning_effort': reasoning_effort, 'model_context_window': ctx_window,
        'model_auto_compact_token_limit': auto_compact, 'approval_policy': 'never',
        'sandbox_mode': 'danger-full-access', 'project_doc_max_bytes': 0, 'web_search': web_search}
    lines = [k + ' = ' + json.dumps(v) for k, v in values.items()]
    if auth_mode == 'gateway':
        provider = {'name': 'RSI task gateway', 'base_url': 'http://model.rsi/v1',
            'env_key': 'RSI_CODEX_GATEWAY_KEY', 'wire_api': 'responses', 'requires_openai_auth': False,
            'supports_websockets': False, 'request_max_retries': 1, 'stream_max_retries': 1}
        lines += ['[model_providers.rsi-task]'] + [k + ' = ' + json.dumps(v) for k, v in provider.items()]
    mcp = request.get('mcp', {})
    servers = read(mcp['config_path']).get('mcpServers', {}) if mcp.get('config_path') else {}
    if set(mcp.get('required_servers', [])) - set(servers):
        raise ValueError('Required MCP server is absent from the explicit configuration')
    for name, item in servers.items():
        lines += ['[mcp_servers.' + json.dumps(name) + ']']
        values = ({'command': item['command'], 'args': item.get('args', []), 'cwd': str(work)}
                  if 'command' in item else {'url': item['url']})
        values.update(required=name in mcp.get('required_servers', []), startup_timeout_sec=30,
            tool_timeout_sec=min(mcp.get('tool_timeout_ms', 300000) / 1000,
                                max(1, request['deadline_epoch'] - time.time())))
        if item.get('env'):
            values['env'] = item['env']
        for key, value in values.items():
            if isinstance(value, dict):
                lines.append(key + ' = { ' + ', '.join(json.dumps(k) + ' = ' + json.dumps(v) for k, v in value.items()) + ' }')
            else:
                lines.append(key + ' = ' + json.dumps(value))
    lines += ['[features]', 'multi_agent = false', 'memories = false']
    (home / 'config.toml').write_text('\n'.join(lines) + '\n')
    schema = work / 'control' / ('codex-schema-' + request['session'] + '.json')
    save(schema, cli['json_schema'])
    output = home / ('final-' + uuid.uuid4().hex + '.json')
    save(Path(request['evidence']) / 'CODEX_CLI.json', {'final_message': str(output),
        'logical_session': request['session'], 'resume': request.get('resume', False),
        'auth_mode': auth_mode, 'web_search': web_search,
        'config': str(home / 'config.toml'), 'schema': str(schema)})
    command = [str(Path(request['native']['codex']).resolve()), 'exec']
    if request.get('resume'):
        command += ['resume', request['session']]
    command += ['--json', '--skip-git-repo-check', '--dangerously-bypass-approvals-and-sandbox',
        '--ignore-rules', '--output-schema', str(schema), '-o', str(output), '-']
    return command


def build_thin_loop_cli(request):
    """Launch the white-box Python thin_loop runtime inside the isolated Host namespace."""
    work = Path(request['workspace'])
    home = work / '.agent-home'
    home.mkdir(exist_ok=True)
    cli = request['cli']
    mcp = request.get('mcp', {})
    required = list(mcp.get('required_servers', []))
    if required:
        path = Path(mcp['config_path'])
        configured = set(read(path).get('mcpServers', {}))
        if not set(required) <= configured:
            raise ValueError('Required MCP server is absent from the explicit configuration')
    script = request['native'].get('thin_loop_script')
    if not script or not Path(script).is_file():
        raise ValueError('thin_loop executor requires an existing native.thin_loop_script path')
    spec_path = home / ('thin-loop-spec-' + uuid.uuid4().hex + '.json')
    spec = {
        'workspace': str(work),
        'session': request['session'],
        'resume': bool(request.get('resume', False)),
        'model': cli['model'],
        'protocol': request['native'].get('protocol', 'responses'),
        'base_url': 'http://model.rsi',
        'max_output_tokens': cli.get('max_output_tokens', 8192),
        'max_turns': cli.get('max_turns'),
        'tools': cli.get('tools', 'Read,Edit,Bash'),
        'json_schema': cli.get('json_schema'),
        'output_path': cli.get('output_path'),
        'mcp_config_path': mcp.get('config_path'),
        'required_servers': required,
        'deadline_epoch': request['deadline_epoch'],
        'middlewares': request['native'].get('thin_loop_middlewares'),
    }
    save(spec_path, spec)
    save(Path(request['evidence']) / 'THIN_LOOP_CLI.json', {
        'spec': str(spec_path),
        'script': str(Path(script).resolve()),
        'logical_session': request['session'],
        'resume': bool(request.get('resume', False)),
        'protocol': spec['protocol'],
    })
    return [str(Path(request['native']['python']).resolve()), '-B', str(Path(script).resolve()), '--spec', str(spec_path)]


@contextmanager
def support_services(request):
    """Run the existing registered service commands, never a second tool backend."""
    evidence = Path(request['evidence'])
    records, owned = [], []
    try:
        for service in request.get('services', []):
            heartbeat = Path(service['heartbeat'])
            record = {'name': service['name'], 'command': service['command'],
                      'heartbeat': str(heartbeat), 'owned': False}
            records.append(record)
            current = read(heartbeat) if heartbeat.exists() else {}
            running = current.get('status') == 'running' and time.time() - current.get('checked_epoch', 0) < 15
            if running:
                binding = service.get('binding')
                if binding and (not Path(binding['path']).exists() or read(binding['path']) != binding['expected']):
                    raise ValueError('Existing support service has a different task binding')
            else:
                env = dict(os.environ)
                if service.get('environment_file'):
                    env.update(read(service['environment_file']))  # Host only; never persisted or passed to the Agent.
                if service.get('pythonpath'):
                    env['PYTHONPATH'] = service['pythonpath']
                for target, binding in service.get('credential_bindings', {}).items():
                    value = None
                    for line in Path(binding['file']).read_text().splitlines():
                        line = line.strip().removeprefix('export ')
                        if line.startswith(binding['variable'] + '='):
                            parsed = shlex.split(line.split('=', 1)[1], comments=True)
                            value = parsed[0] if parsed else ''
                            break
                    if not value:
                        raise ValueError('Registered Host credential variable is unavailable: ' + binding['variable'])
                    env[target] = value
                log = (evidence / ('service-' + service['name'] + '.log')).open('a')
                process = subprocess.Popen(service['command'], cwd=request['workspace'], env=env,
                                           stdout=log, stderr=log, start_new_session=True)
                owned.append((process, log, heartbeat))
                record.update(owned=True, pid=process.pid)
                until = min(request['deadline_epoch'], time.time() + 15)
                while time.time() < until:
                    current = read(heartbeat) if heartbeat.exists() else {}
                    if current.get('status') == 'running' and time.time() - current.get('checked_epoch', 0) < 15:
                        break
                    if process.poll() is not None:
                        raise RuntimeError('Required support service failed: ' + service['name'])
                    time.sleep(.1)
                else:
                    raise TimeoutError('Required support service did not become ready within the task deadline')
                binding = service.get('binding')
                if binding and read(binding['path']) != binding['expected']:
                    raise ValueError('Started support service has a different binding')
            save(evidence / 'SERVICES.json', records)
        yield
    finally:
        for process, log, heartbeat in reversed(owned):
            if process.poll() is None:
                terminate_tree(process.pid)
                process.wait(timeout=3)
            log.close()
            current = read(heartbeat) if heartbeat.exists() else {}
            save(heartbeat, {**current, 'status': 'stopped', 'checked_epoch': time.time()})
        save(evidence / 'SERVICES.json', records)


def run_request(request):
    if request.get('schema_version') != 1:
        raise ValueError('Unsupported native Host request')
    if not request.get('model_gateway'):
        raise ValueError('native-turn requires a caller-owned shared model gateway; legacy turn remains unchanged')
    expected = request.get('expected_host_commit')
    version = source_revision()
    workspace, evidence = Path(request['workspace']).resolve(), Path(request['evidence']).resolve()
    if request['deadline_epoch'] <= time.time():
        raise TimeoutError('Original native deadline expired')
    if (evidence / 'RESULT.json').exists() or (evidence / 'events.jsonl').exists():
        raise ValueError('Preserve the existing native evidence; use a genuinely new invocation')
    evidence.mkdir(parents=True, exist_ok=True)
    (workspace / 'control').mkdir(parents=True, exist_ok=True)
    save(evidence / 'HOST_REQUEST.json', request)
    save(evidence / 'HOST_VERSION.json', {'commit': version, 'source': str(ROOT), 'runtime': str(RUNTIME)})
    references = request.get('resource_references')
    if references:
        from rsi_ml.resources import restore_references
        restore_references(workspace, read(request['resource_registry']), references)
    sys.path.insert(0, str(RUNTIME))
    from ds41_runtime import run_turn
    declared_output=request['cli'].get('output_path')
    output_before=(Path(declared_output).stat().st_mtime_ns
                   if declared_output and Path(declared_output).is_file() else None)
    began = time.time()
    try:
        if expected and expected != version:
            raise ValueError('Host revision differs from the caller frozen version')
        mounts = workspace / 'control/RESOURCE_MOUNTS.json'
        active = [item['target'] if isinstance(item, dict) else item
                  for item in (read(mounts) if mounts.exists() else [])]
        active += [item['target'] if isinstance(item, dict) else item for item in request.get('readonly', [])]
        save(workspace/'control/RESOURCE_ACTIVE_MOUNTS.json', {'paths': active, 'session': request['session']})
        turn_ro = list((request.get('native') or {}).get('readonly_paths') or [])
        save(workspace/'control/TURN_READONLY_MOUNTS.json', turn_ro)
        from rsi_ml.resource_scope import enter_partition
        n = request['native']
        partition = enter_partition(n)
        if partition:
            save(evidence / 'RESOURCE_PARTITION.json', partition)
            # The kernel already restricts this process to its own CPU set.
            n = {**n, 'cpu_slot': None}
        with support_services(request):
            prompt=request['prompt']
            registry=request.get('resource_registry')
            if registry:
                from rsi_ml.resources import write_context
                facts=write_context(workspace,read(registry),native=n)
                save(evidence/'RESOURCE_CONTEXT.json',facts)
                text=(workspace/'control/RESOURCE_CONTEXT.md').read_text()
                (evidence/'RESOURCE_CONTEXT.md').write_text(text)
                prompt+='\n\n'+text
            (evidence/'PROMPT.txt').write_text(prompt)
            result = run_turn(workspace, evidence, prompt, request['session'], request.get('resume', False),
                request['deadline_epoch'], threads=n.get('threads', 2), cpu_slot=n.get('cpu_slot', 0),
                memory_gib=n.get('memory_gib', 4), max_turns=request['cli'].get('max_turns', 48),
                readonly_extra=request.get('readonly', []), execution=request)
        output = request['cli'].get('output_path')
        if (result.get('exit_code')==0 and result.get('failure')=='CODEX_STRUCTURED_OUTPUT_MISSING' and output):
            target=Path(output).resolve()
            if not target.is_relative_to(workspace):raise ValueError('Structured output must remain in the owned workspace')
            if target.is_file() and target.stat().st_mtime_ns!=output_before:
                try:declared=decode_native_object(target.read_text())
                except ValueError:pass
                else:
                    save(evidence/'DECLARED_OUTPUT_RECOVERY.json',{'original_failure':result['failure'],'source':str(target)})
                    result={**result,'failure':None,'completed':True,
                        'result_event':{**(result.get('result_event') or {}),'structured_output':declared},
                        'structured_output_source':'declared_output_file'}
        code = result['exit_code']
        failure = result.get('failure')
        if (result.get('result_event') or {}).get('subtype') == 'error_max_turns':
            failure = 'CLAUDE_MAX_TURNS'
        if not result['completed'] or failure:
            code = code or 1
        structured = (result.get('result_event') or {}).get('structured_output')
        if code == 0 and output and isinstance(structured, dict):
            if not Path(output).resolve().is_relative_to(workspace):
                raise ValueError('Structured output must remain in the owned workspace')
            save(output, structured)
        receipt = {'exit_code': code, 'backend': 'native', 'native_version': result.get('native_version'),
                   'executor': request['native'].get('executor', 'claude'),
                   'auth_mode': (request['cli'].get('auth_mode') or request['native'].get('codex_auth_mode')
                                 or ('gateway' if request['native'].get('executor') == 'codex' else None)),
                   'session_id': result.get('session_id'),
                   'response_models': result['response_models'], 'mcp_servers': result.get('mcp_servers', []),
                   'required_mcp': request.get('mcp', {}).get('required_servers', []),
                   'failure': failure, 'namespace_cleanup_pending': result.get('namespace_cleanup_pending', False),
                   'native_error': result.get('native_error'),
                   'usage': (result.get('result_event') or {}).get('usage'),
                   'cleanup_pid': result.get('cleanup_pid'), 'seconds': time.time() - began}
        receipt['structured_output_source']=result.get('structured_output_source')
        save(evidence / 'EXIT.json', receipt)
        return code
    except Exception as error:
        save(evidence / 'EXIT.json', {'exit_code': 1, 'backend': 'native',
             'failure': type(error).__name__, 'detail': str(error)[:500], 'seconds': time.time() - began})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args(argv)
    def interrupted(*_):
        raise SystemExit(130)
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        return run_request(read(args.request))
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
