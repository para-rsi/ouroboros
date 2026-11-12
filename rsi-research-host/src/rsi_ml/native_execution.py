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

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / 'control/housing-v3-ds41-20261023'


def read(path):
    return json.loads(Path(path).read_text())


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
            '--disallowedTools', cli.get('disallowed_tools', 'Agent,Task,TeamCreate,TeamDelete,SendMessage'),
            '--max-turns', str(cli.get('max_turns', 48)), '--output-format', 'stream-json', '--verbose',
            '--resume' if request.get('resume') else '--session-id', request['session'], '-p', request['prompt']]
    if cli.get('json_schema'):
        argv += ['--json-schema', json.dumps(cli['json_schema'])]
    for path in request.get('readonly', []):
        argv += ['--add-dir', str(path['target'] if isinstance(path, dict) else path)]
    return argv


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
    version = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    if expected and expected != version:
        raise ValueError('Host revision differs from the caller frozen version')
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
    began = time.time()
    try:
        with support_services(request):
            n = request['native']
            result = run_turn(workspace, evidence, request['prompt'], request['session'], request.get('resume', False),
                request['deadline_epoch'], threads=n.get('threads', 2), cpu_slot=n.get('cpu_slot', 0),
                memory_gib=n.get('memory_gib', 4), max_turns=request['cli'].get('max_turns', 48),
                readonly_extra=request.get('readonly', []), execution=request)
        code = result['exit_code']
        if not result['completed'] or result.get('failure'):
            code = code or 1
        structured = (result.get('result_event') or {}).get('structured_output')
        output = request['cli'].get('output_path')
        if code == 0 and output and isinstance(structured, dict):
            if not Path(output).resolve().is_relative_to(workspace):
                raise ValueError('Structured output must remain in the owned workspace')
            save(output, structured)
        receipt = {'exit_code': code, 'backend': 'native', 'native_version': result.get('native_version'),
                   'response_models': result['response_models'], 'mcp_servers': result.get('mcp_servers', []),
                   'required_mcp': request.get('mcp', {}).get('required_servers', []),
                   'failure': result.get('failure'), 'namespace_cleanup_pending': result.get('namespace_cleanup_pending', False),
                   'cleanup_pid': result.get('cleanup_pid'), 'seconds': time.time() - began}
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
