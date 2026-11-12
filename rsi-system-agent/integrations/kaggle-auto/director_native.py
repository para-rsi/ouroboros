"""A native CC invocation inside the existing Research Host namespace."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from rsi_agent.bridge import write_json


TOOLS = {'director': 'Read,Bash', 'executor': 'Read,Edit,Bash'}
DIRECTOR_PERMISSIONS = 'Read,Bash'  # Filesystem writes are confined by the existing namespace mounts.


def output_schema(role):
    string = {'type': 'string'}
    array = {'type': 'array', 'items': string}
    task = {'type': 'object', 'properties': {k: string for k in
        ('id', 'question', 'hypothesis', 'startpoint')}, 'required': [
        'id', 'question', 'hypothesis', 'startpoint', 'metrics', 'rules', 'budget', 'return_conditions', 'boundaries']}
    task['properties'].update({k: {} for k in ('metrics', 'rules', 'budget', 'return_conditions', 'boundaries')})
    if role == 'director':
        properties = {'id': string, 'action': {'enum': ['dispatch', 'stop', 'wait', 'finish']},
                      'based_on_revision': {'type': 'integer'},
                      'reason': string, 'evidence_refs': array,
                      'tasks': {'type': 'array', 'items': task}, 'task_ids': array,
                      'candidate': {'type': ['object', 'null']}}
        required = ['id', 'action', 'reason', 'evidence_refs', 'based_on_revision']
    else:
        properties = {'schema_version': {'const': 1}, 'task_id': string,
            'status': {'enum': ['completed', 'failed', 'blocked', 'budget_exhausted']},
            'conclusion': string, 'reason': string, 'evidence_level': string,
            'evaluation': {'type': 'object', 'properties': {'config': {}, 'results': {}}, 'required': ['config', 'results']},
            'negative_findings': array, 'artifacts': array, 'raw_records': array,
            'candidate': {'type': ['object', 'null']}}
        required = list(properties)
    return {'type': 'object', 'properties': properties, 'required': required}


def argv(spec):
    command = [spec['native']['claude'], '--bare', '--setting-sources', '',
            '--strict-mcp-config', '--mcp-config', '{"mcpServers":{}}',
            '--model', spec['model'], '--permission-mode', 'dontAsk',
            '--tools', TOOLS[spec['role']], '--allowedTools',
            DIRECTOR_PERMISSIONS if spec['role'] == 'director' else TOOLS['executor'],
            '--disallowedTools', 'Agent,Task,TeamCreate,TeamDelete,SendMessage',
            '--max-turns', str(spec['native'].get('max_turns', 48)),
            '--json-schema', json.dumps(output_schema(spec['role'])),
            '--output-format', 'stream-json', '--verbose',
            '--resume' if spec.get('resume') else '--session-id', spec['session'],
            '-p', spec['prompt']]
    for path in spec.get('readonly', []):
        command += ['--add-dir', str(path)]
    return command


def run(spec):
    evidence = Path(spec['evidence'])
    evidence.mkdir(parents=True, exist_ok=True)
    if spec['backend'] == 'simulation':
        # Explicit fixture execution: it proves controller behavior, never model behavior.
        fixture = spec['fixture']
        time.sleep(fixture.get('delay_seconds', 0))
        if not fixture.get('omit_output'):
            write_json(spec['output'], fixture['output'])
        write_json(evidence / 'EXIT.json', {'exit_code': fixture.get('exit_code', 0), 'backend': 'simulation'})
        return fixture.get('exit_code', 0)
    host = Path(spec['native']['host_source']).resolve()
    namespace = Path(spec.get('host_namespace', host / 'control/housing-v3-ds41-20261023/ds41_namespace.py'))
    proxy_source = Path(spec.get('host_proxy', host / 'src/rsi_ml/proxy.py'))
    loader = importlib.util.spec_from_file_location('director_host_proxy', proxy_source)
    proxy = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(proxy)
    proxy.B = evidence  # The reused proxy records only this invocation's network log.
    (evidence / 'evidence/network').mkdir(parents=True, exist_ok=True)

    class Forward(proxy.Handler):
        def handle(self):
            first = self.rfile.peek(8192).split(b'\r\n', 1)[0]
            if not first.startswith(b'POST http://model.rsi/'):
                return super().handle()
            request_line = self.rfile.readline().decode().split()
            path = request_line[1].split('model.rsi', 1)[1]
            headers = {}
            while True:
                line = self.rfile.readline()
                if line in (b'\r\n', b''):
                    break
                name, value = line.decode().split(':', 1)
                headers[name.lower()] = value.strip()
            body = self.rfile.read(int(headers.get('content-length', 0)))
            headers = {k: v for k, v in headers.items() if k in ('content-type', 'anthropic-version', 'anthropic-beta')}
            headers['X-RSI-Owner'] = spec['owner']
            url = f"http://127.0.0.1:{spec['gateway_port']}" + path
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                try:
                    remote = opener.open(urllib.request.Request(url, data=body, headers=headers), timeout=130)
                except urllib.error.HTTPError as error:
                    remote = error
                self.wfile.write(f'HTTP/1.1 {remote.status} Response\r\nContent-Type: {remote.headers.get("Content-Type", "text/event-stream")}\r\nConnection: close\r\n\r\n'.encode())
                with remote:
                    for line in remote:
                        self.wfile.write(line)
                        self.wfile.flush()
            except (OSError, urllib.error.URLError):
                return

    socket_root = Path(os.environ.get('XDG_RUNTIME_DIR', '/tmp')) / ('rsi-director-' + str(os.getuid()))
    socket_root.mkdir(exist_ok=True)
    sock = socket_root / f'{os.getpid()}.sock'
    server = proxy.Server(str(sock), Forward)
    server.run = 'network'
    server.public_hosts = set(spec['native'].get('public_hosts', []))
    sock.chmod(0o600)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    workspace = Path(spec['workspace'])
    for name in ('artifacts', '.agent-home', 'control'):
        (workspace / name).mkdir(exist_ok=True)
    write_json(workspace / 'control/settings.json', {'autoMemoryEnabled': False})
    command = argv(spec)
    command += ['--settings', str(workspace / 'control/settings.json')]
    command = ['/usr/bin/env', f"CLAUDE_CODE_MAX_OUTPUT_TOKENS={spec['max_output_tokens']}",
               'CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=0', *command]
    shell = evidence / 'bash'
    shell.write_text("#!/usr/bin/python3\nimport os,sys\na=[x for x in sys.argv[1:] if x not in ['-l','--login']]\na=['-c' if x=='-lc' else x for x in a]\nos.execv('/opt/rsi/real-bash',['bash','--noprofile','--norc',*a])\n")
    shell.chmod(0o700)
    rootfs = evidence / 'rootfs'
    rootfs.mkdir(exist_ok=True)
    readonly = [str(Path(p).resolve()) for p in spec['readonly']]
    readonly += [str(Path(spec['native']['claude']).resolve().parent), str(Path(sys.base_prefix))]
    # The Python interpreter used by an explicit training environment may be a symlink.
    for p in spec['native'].get('readonly_paths', []):
        readonly.append(str(Path(p).resolve()))
    job = {'rootfs': str(rootfs), 'workspace': str(workspace), 'config': '/tmp/no-codex',
           'python_bin': spec['native'].get('python_bin', '/usr/bin'), 'threads': spec['native'].get('threads', 2),
           'cpu_slot': spec.get('cpu_slot'), 'tool_memory_gib': spec['native'].get('memory_gib', 4),
           'readonly': list(dict.fromkeys(readonly)), 'writable': [str(workspace)],
           'socket': str(sock), 'bash': str(shell), 'command': command, 'prompt': '',
           'ds41_agent': True, 'model': spec['model'], 'model_base_url': 'http://model.rsi'}
    receipt = evidence / 'PAYLOAD_EXIT.json'
    receipt_fd = os.open(receipt, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    job['exit_receipt_fd'] = receipt_fd
    write_json(evidence / 'namespace.json', job)
    write_json(evidence / 'LAUNCH.json', {'argv': command, 'session': spec['session'],
               'owner': spec['owner'], 'recursive_agents': False, 'backend': 'native',
               'deadline_epoch': spec['deadline_epoch'], 'namespace_source': str(namespace)})
    environment = {k: v for k, v in os.environ.items() if k in ('PATH', 'LANG', 'TZ')}
    environment['RSI_DS41_PROVIDER_KEY'] = 'task-local-gateway'  # Real credential stays in the controller.
    process = None
    cleanup_pending = False
    try:
        with (evidence / 'events.jsonl').open('w') as out, (evidence / 'stderr.log').open('w') as err:
            process = subprocess.Popen(['unshare', '--user', '--map-root-user', '--mount', '--net',
                '--pid', '--fork', '--kill-child', spec['native']['python'], str(namespace),
                str(evidence / 'namespace.json')], stdout=out, stderr=err, env=environment, pass_fds=(receipt_fd,))
            os.close(receipt_fd)
            receipt_fd = None
            code = None
            while process.poll() is None:
                # Host's payload receipt distinguishes completed work from slow
                # kernel namespace cleanup; cleanup never extends the research window.
                try:
                    observed = json.loads(receipt.read_text())
                except (OSError, ValueError):
                    observed = {}
                if type(observed.get('exit_code')) is int:
                    code = observed['exit_code']
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        cleanup_pending = True
                    break
                if time.time() >= spec['deadline_epoch']:
                    raise subprocess.TimeoutExpired(process.args, 0)
                time.sleep(.05)
            if code is None:
                code = process.returncode
        native_version = None
        response_models = set()
        for line in (evidence / 'events.jsonl').read_text().splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get('type') == 'system' and event.get('subtype') == 'init':
                native_version = event.get('claude_code_version')
            if event.get('type') == 'assistant' and event.get('message', {}).get('model'):
                response_models.add(event['message']['model'])
            if event.get('type') == 'result':
                if event.get('is_error'):
                    code = code or 1
                elif isinstance(event.get('structured_output'), dict) and code == 0:
                    write_json(spec['output'], event['structured_output'])
        write_json(evidence / 'EXIT.json', {'exit_code': code, 'backend': 'native',
                   'native_version': native_version, 'response_models': sorted(response_models),
                   'namespace_cleanup_pending': cleanup_pending,
                   'cleanup_pid': process.pid if cleanup_pending else None})
        return code
    except subprocess.TimeoutExpired:
        if process:
            process.kill()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                cleanup_pending = True
        write_json(evidence / 'EXIT.json', {'exit_code': 124, 'backend': 'native', 'reason': 'deadline'})
        return 124
    finally:
        if receipt_fd is not None:
            os.close(receipt_fd)
        if process is not None and process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass  # Kernel cleanup can remain pending after the owned payload has exited.
        server.shutdown()
        server.server_close()
        sock.unlink(missing_ok=True)


if __name__ == '__main__':
    def interrupted(*_):
        raise SystemExit(130)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    raise SystemExit(run(json.loads(Path(sys.argv[1]).read_text())))
