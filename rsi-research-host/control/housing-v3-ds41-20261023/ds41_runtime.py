"""Campaign-local DS4.1 actor using the installed Claude CLI and existing namespace/proxy."""
from pathlib import Path
import json
import os
import re
import queue
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rsi_ml import proxy
from gpu_transfer import CampaignRemoteGPU as RemoteGPU

MODEL = os.environ.get('RSI_MODEL', 'deepseek-v4.1-flash-1017')
CLIENT = Path(os.environ.get('RSI_CLAUDE_BIN', shutil.which('claude') or '/usr/bin/claude'))
CLIENT_ROOT = Path(os.environ.get('RSI_CLAUDE_ROOT', str(CLIENT.resolve().parent)))
ENV = Path(os.environ.get('RSI_HOST_ENV', sys.prefix))
EXTRA_ENV = Path(os.environ.get('RSI_TRAINING_ENV', str(ENV)))
PYTHON = Path(sys.base_prefix)
UV = Path(os.environ.get('RSI_UV_BIN', shutil.which('uv') or '/usr/bin/uv'))
PUBLIC = {'cloud.phanthy.com', 'arxiv.org', 'export.arxiv.org', 'openreview.net',
          'proceedings.mlr.press', 'pytorch.org', 'docs.pytorch.org', 'github.com',
          'raw.githubusercontent.com', 'pypi.org', 'files.pythonhosted.org',
          'pypi.tuna.tsinghua.edu.cn', 'docs.python.org', 'numpy.org', 'pandas.pydata.org',
          'docs.scipy.org', 'scikit-learn.org', 'catboost.ai', 'lightgbm.readthedocs.io',
          'xgboost.readthedocs.io'}


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def provider_key():
    value = os.environ.get('RSI_MODEL_API_KEY')
    if value:
        return value
    key_file = os.environ.get('RSI_KAGGLE_PROVIDER_KEY_FILE')
    if key_file:
        for line in Path(key_file).read_text().splitlines():
            match = re.match(r'\s*(?:export\s+)?(?:RSI_MODEL_API_KEY|KAGGLE_PHANROUTER_API_KEY|PHANROUTER_IMAGE_API_KEY)\s*=\s*(.*)', line)
            if match:
                values = shlex.split(match.group(1), comments=True)
                if values:
                    return values[0]
    raise RuntimeError('Set RSI_MODEL_API_KEY or RSI_KAGGLE_PROVIDER_KEY_FILE')


class CampaignProxyHandler(proxy.Handler):
    def handle(self):
        # Default campaigns are gateway-only; only explicit chatgpt subscription turns open OpenAI via proxy:17890.
        if not getattr(self.server, 'allow_openai_subscription', False):
            first = self.rfile.peek(8192).split(b'\r\n', 1)[0].lower()
            if any(host in first for host in [b'api.openai.com', b'chatgpt.com', b'auth.openai.com']):
                self.wfile.write(b'HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
                return
        return super().handle()


def namespace_exiting(pid):
    """A wrapper in do_exit may still retain pipes while mounts are cleaned up."""
    proc = Path('/proc') / str(pid)
    try:
        state = (proc/'stat').read_text().rsplit(')',1)[1].split()[0]
        return (state == 'D' and (proc/'wchan').read_text().strip() == 'flush_workqueue'
                and not (proc/'task'/str(pid)/'children').read_text().strip())
    except (FileNotFoundError,PermissionError,ProcessLookupError):
        return False


def read_payload_exit(path):
    try:
        value = json.loads(Path(path).read_text())
        return value if isinstance(value.get('exit_code'),int) else None
    except (FileNotFoundError,ValueError):
        return None

def run_turn(workspace, evidence, prompt, session, resume, deadline, *, threads=16,
             cpu_slot=0, memory_gib=200, seed=2026102101, remote_settings=None,
             max_turns=96, on_event=None, readonly_extra=(), command_override=None, execution=None):
    native = (execution or {}).get('native', {})
    strict_readonly_mounts = bool(native.get('strict_readonly_mounts', False))
    allow_writable_control = bool(native.get('allow_writable_control', False))
    readonly_git_metadata = bool(native.get('readonly_git_metadata', False))
    if strict_readonly_mounts and Path(workspace).is_symlink():
        raise ValueError('strict_readonly_mounts refuses symlink workspace')
    workspace, evidence = Path(workspace).resolve(), Path(evidence).resolve()
    from rsi_ml.native_execution import build_cli, terminate_tree
    cli = (execution or {}).get('cli', {})
    gateway = (execution or {}).get('model_gateway')
    model = cli.get('model', MODEL)
    executor = native.get('executor', 'claude')
    codex = executor == 'codex'
    codex_auth_mode = (cli.get('auth_mode') or native.get('codex_auth_mode') or 'gateway') if codex else None
    codex_chatgpt = codex and command_override is None and codex_auth_mode == 'chatgpt'
    thin_loop = executor == 'thin_loop'
    client = Path(native['codex'] if codex else (native.get('python', ENV / 'bin/python') if thin_loop else native.get('claude', CLIENT)))
    interpreter = str(native.get('python', ENV / 'bin/python'))
    mounts = workspace / 'control/RESOURCE_MOUNTS.json'
    if not strict_readonly_mounts and mounts.is_file():
        readonly_extra = [*readonly_extra, *json.loads(mounts.read_text())]
    from rsi_ml.baseline_m0 import required_for
    if required_for(workspace):
        from rsi_ml.baseline_m0 import validate
        validate(workspace, session_id=session if command_override is None else None,
                 readonly_extra=readonly_extra)
        if command_override is None:
            from rsi_ml.baseline_m0 import check_launch
            check_launch(workspace)
    evidence.mkdir(parents=True, exist_ok=execution is not None)
    if time.time() >= deadline:
        raise RuntimeError('The registered deadline is exhausted')
    key = ('task-local-gateway' if gateway else provider_key()) if command_override is None else None
    for name in ['artifacts', '.agent-home']:
        (workspace / name).mkdir(exist_ok=True)
    settings = workspace / 'control/agent-settings.json'
    if not settings.exists():
        save(settings, {'alwaysThinkingEnabled': True, 'effortLevel': 'high', 'autoMemoryEnabled': False})
    identity = 'ds41-' + workspace.name + '-' + evidence.name
    network = evidence / 'network' if execution is not None else ROOT / 'evidence' / identity
    network.mkdir(parents=True, exist_ok=True)
    socket_dir = Path(os.environ.get('XDG_RUNTIME_DIR', '/tmp')) / ('rsi-host-' + str(os.getuid()))
    socket_dir.mkdir(parents=True, exist_ok=True)
    socket_path = socket_dir / (str(os.getpid()) + '-' + uuid.uuid4().hex[:12] + '.sock')
    if socket_path.exists():
        socket_path.unlink()
    server = proxy.Server(str(socket_path), CampaignProxyHandler)
    server.run, server.public_hosts = identity, PUBLIC
    if execution is not None:
        server.public_hosts = set(native.get('public_hosts', []))
        server.evidence_dir = evidence / 'network'
        server.evidence_dir.mkdir(exist_ok=True)
    if gateway:
        server.model_gateway = gateway
    auth_target = workspace / '.agent-home' / 'auth.json'
    auth_existed_before = auth_target.exists()
    codex_auth_src = None
    if codex_chatgpt:
        codex_auth_src = Path(native.get('codex_auth_file') or (Path.home() / '.codex/auth.json')).expanduser().resolve()
        if not codex_auth_src.is_file():
            raise FileNotFoundError('Codex subscription auth file missing: ' + str(codex_auth_src))
        server.allow_openai_subscription = True
    socket_path.chmod(0o600)
    remote = RemoteGPU(remote_settings, workspace, evidence) if remote_settings else None
    if remote:
        server.remote_gpu = remote
    threading.Thread(target=server.serve_forever, daemon=True).start()
    rootfs = evidence / 'rootfs'
    rootfs.mkdir()
    shell = evidence / 'bash'
    shell.write_text("#!/usr/bin/python3\nimport os,sys\na=[x for x in sys.argv[1:] if x not in ['-l','--login']]\na=['-c' if x=='-lc' else x for x in a]\nos.execv('/opt/rsi/real-bash',['bash','--noprofile','--norc',*a])\n")
    shell.chmod(0o700)
    mcp_enabled = ((workspace / 'artifacts/mcp-search/server.py').is_file()
                   and (workspace / 'control/MCP_SEARCH.json').is_file())
    if mcp_enabled:
        mcp_config = json.dumps({'mcpServers': {'search': {
            'command': str(workspace / 'artifacts/python'),
            'args': [str(workspace / 'artifacts/mcp-search/server.py')],
            'env': {'MCP_WORKSPACE': str(workspace)}}}})
        allowed = ('Read,Write,Edit,Bash,Glob,Grep,WebFetch,'
                   'mcp__search__web_search,mcp__search__web_fetch,mcp__search__kaggle_read')
    else:
        mcp_config = '{"mcpServers":{}}'
        allowed = 'Read,Write,Edit,Bash,Glob,Grep,WebFetch'
    command = [str(CLIENT), '--bare', '--setting-sources', '', '--strict-mcp-config',
               '--mcp-config', mcp_config, '--settings', str(settings),
               '--effort', 'high', '--model', MODEL, '--permission-mode', 'dontAsk',
               '--tools', 'Read,Write,Edit,Bash,Glob,Grep,WebFetch',
               '--allowedTools', allowed,
               '--max-turns', str(max_turns), '--output-format', 'stream-json', '--verbose',
               '--resume' if resume else '--session-id', session, '-p']
    if command_override is not None:
        command = list(command_override)
    elif execution is not None:
        command = build_cli(execution, settings)
    control_ro_items = []
    if allow_writable_control:
        for fname in (
            'agent-settings.json',
            'RESOURCE_ACTIVE_MOUNTS.json',
            'RESOURCE_MOUNTS.json',
            'RESOURCE_CONTEXT.md',
            'MCP_SEARCH.json',
            'codex-schema-' + str(session) + '.json',
        ):
            c_item = workspace / 'control' / fname
            if c_item.is_file() and not c_item.is_symlink():
                control_ro_items.append(c_item)
    else:
        control_ro_items.append(workspace / 'control')
    readonly = list(dict.fromkeys(str(p.absolute()) for p in [PYTHON, ENV, EXTRA_ENV, CLIENT_ROOT, UV, *control_ro_items] if p.exists()))
    if execution is not None:
        readonly = list(dict.fromkeys(str(p.absolute()) for p in
            [PYTHON, ENV, Path(interpreter).parent.parent, client.resolve().parent, *control_ro_items] if p.exists()))
    for executable in [Path(sys.executable), Path(interpreter), ENV / 'bin/python', EXTRA_ENV / 'bin/python']:
        if executable.is_symlink():
            target = executable.readlink()
            target = target if target.is_absolute() else executable.parent / target
            prefix = target.parent.parent.absolute()
            if prefix.exists() and str(prefix) not in readonly:
                readonly.append(str(prefix))
    if not strict_readonly_mounts:
        for name in ['data', '.agents']:
            if (workspace / name).exists():
                readonly.append(str((workspace / name).resolve()))
    if readonly_git_metadata:
        git_dir = workspace / '.git'
        if git_dir.is_symlink() or not git_dir.is_dir():
            raise ValueError('readonly_git_metadata requires a non-symlink .git directory inside workspace')
        git_dir_str = str(git_dir.resolve())
        if git_dir_str not in readonly:
            readonly.append(git_dir_str)
        sub_git_dir = workspace / 'rsi-skills' / '.git'
        if sub_git_dir.is_dir() and not sub_git_dir.is_symlink():
            sub_git_str = str(sub_git_dir.resolve())
            if sub_git_str not in readonly:
                readonly.append(sub_git_str)
    readonly.extend(p if isinstance(p, dict) else str(Path(p).resolve()) for p in readonly_extra)
    if codex_chatgpt and codex_auth_src is not None:
        readonly.append({'source': str(codex_auth_src), 'target': str(auth_target)})
    extra_env = {}
    _ALLOWED_EXTRA_ENV = ('PYTHONPATH', 'PYTHONDONTWRITEBYTECODE')
    if isinstance(native.get('extra_env'), dict):
        for k, v in native['extra_env'].items():
            if k in _ALLOWED_EXTRA_ENV and v is not None:
                extra_env[str(k)] = str(v)
    if thin_loop and native.get('thin_loop_pythonpath'):
        extra_env['PYTHONPATH'] = ':'.join(str(p) for p in native['thin_loop_pythonpath'])
    job = {'rootfs': str(rootfs), 'workspace': str(workspace), 'config': str(workspace / '.agent-home') if codex else '/tmp/no-codex',
           'deadline_epoch': deadline,
           'python_bin': native.get('python_bin', str(workspace / '.venv/bin')), 'threads': threads, 'cpu_slot': cpu_slot,
           'tool_memory_gib': memory_gib, 'seed': seed, 'gpu': '',
           'readonly': readonly, 'writable': [str(workspace), str((workspace / 'artifacts').resolve())],
           'socket': str(socket_path), 'bash': str(shell), 'command': command,
           'prompt': prompt if command_override is None else '',
           'ds41_agent': command_override is None and not codex and not thin_loop,
           'codex_agent': codex and command_override is None,
           'codex_chatgpt_auth': codex_chatgpt,
           'thin_loop_agent': thin_loop and command_override is None,
           'extra_env': extra_env,
           'model': model,
           'model_max_output_tokens': cli.get('max_output_tokens', 16384),
           'mcp_tool_timeout_ms': min((execution or {}).get('mcp', {}).get('tool_timeout_ms', 300000), max(1, int((deadline-time.time())*1000))),
           'model_base_url': 'http://model.rsi' if gateway else os.environ.get('RSI_MODEL_BASE_URL', 'https://cloud.phanthy.com/phanrouter')}
    receipt_path = evidence/'PAYLOAD_EXIT.json'
    receipt_fd = os.open(receipt_path, os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o600)
    job['exit_receipt_fd'] = receipt_fd
    save(evidence / 'namespace.json', job)
    save(evidence / 'request.json', {'model': model, 'session': session, 'resume': resume,
                                   'deadline_epoch': deadline, 'prompt': prompt})
    environment = ({k: v for k, v in os.environ.items() if k in ('PATH', 'LANG', 'TZ', 'LD_LIBRARY_PATH')}
                   if execution is not None else dict(os.environ))
    if key:
        environment['RSI_DS41_PROVIDER_KEY'] = key
    launch = ['unshare', '--user', '--map-root-user', '--mount', '--net', '--pid', '--fork',
              '--kill-child', interpreter, str(HERE / 'ds41_namespace.py'),
              str(evidence / 'namespace.json')]
    started = time.time()
    save(evidence / 'LAUNCH.json', {'argv': command, 'namespace_argv': launch, 'session': session,
        'deadline_epoch': deadline, 'shared_gateway_owner': gateway.get('owner') if gateway else None})
    result = {'model': model, 'session_id': session, 'started_epoch': started,
              'deadline_epoch': deadline, 'tools': [], 'response_models': [], 'result_event': None}
    if codex:
        result['native_version'] = subprocess.run([str(client), '--version'], capture_output=True, text=True, timeout=15).stdout.strip()
        result['model_evidence'] = (
            'codex subscription (chatgpt auth) via proxy:17890; usage from CLI turn.completed'
            if codex_chatgpt else
            'caller-owned Responses gateway; CLI events do not expose provider model IDs'
        )
        result['mcp_servers'] = [{'name': name, 'status': 'configured_required'} for name in (execution or {}).get('mcp', {}).get('required_servers', [])]
    process = None
    def terminate():
        if process is not None and process.poll() is None:
            if result.get('namespace_cleanup_pending'):
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                return
            terminate_tree(process.pid)
    timer = threading.Timer(max(0, deadline - time.time()), terminate)
    try:
        process = subprocess.Popen(launch, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, env=environment, start_new_session=True, pass_fds=(receipt_fd,))
        os.close(receipt_fd)
        receipt_fd = None
        result['pid'] = process.pid
        save(evidence / 'process.json', result)
        timer.daemon = True
        timer.start()
        def errors():
            with (evidence / 'stderr.log').open('w') as out:
                for line in process.stderr:
                    out.write(line.replace(key, '[REDACTED]') if key else line)
                    out.flush()
        error_thread = threading.Thread(target=errors, daemon=True)
        error_thread.start()
        lines = queue.Queue()
        def output_lines():
            try:
                for line in process.stdout:lines.put(line)
            finally:lines.put(None)
        threading.Thread(target=output_lines,daemon=True).start()
        last_line = time.time()
        with (evidence / 'events.jsonl').open('w') as out:
            while True:
                try:line = lines.get(timeout=0.5)
                except queue.Empty:
                    receipt = read_payload_exit(receipt_path)
                    if receipt is not None and time.time()-last_line >= 1:
                        result['payload_exit'] = receipt
                        break
                    if namespace_exiting(process.pid) and result['response_models']:
                        result['namespace_cleanup_pending'] = True
                        break
                    continue
                if line is None:break
                last_line = time.time()
                line = line.replace(key, '[REDACTED]') if key else line
                out.write(line)
                out.flush()
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if codex:
                    kind = event.get('type')
                    if kind == 'thread.started':
                        actual = event['thread_id']
                        if resume and actual != session:
                            result['failure'] = 'CODEX_RESUME_SESSION_CHANGED'
                            terminate()
                            break
                        result['session_id'] = actual
                        save(evidence / 'NATIVE_SESSION.json', {'logical_session': session, 'actual_session': actual})
                    if kind == 'item.completed':
                        item = event.get('item', {})
                        if item.get('type') in ('command_execution', 'mcp_tool_call'):
                            result['tools'].append(item.get('tool', item['type']))
                    if kind == 'turn.completed':
                        result['result_event'] = {'is_error': False, 'usage': event.get('usage', {})}
                    if kind == 'turn.failed':
                        result['failure'] = 'CODEX_TURN_FAILED'
                        result['native_error'] = event.get('error')
                if event.get('type') == 'system' and event.get('subtype') == 'init':
                    result['native_version'] = event.get('claude_code_version')
                    result['mcp_servers'] = event.get('mcp_servers', [])
                    expected = set((execution or {}).get('mcp', {}).get('required_servers', []))
                    connected = {s['name'] for s in result['mcp_servers'] if s.get('status') == 'connected'}
                    if expected - connected:
                        result['failure'] = 'REQUIRED_MCP_UNAVAILABLE'
                        terminate()
                        break
                if event.get('type') == 'assistant':
                    message = event.get('message', {})
                    if message.get('model') not in result['response_models']:
                        result['response_models'].append(message.get('model'))
                    result['tools'] += [x['name'] for x in message.get('content', [])
                                        if isinstance(x, dict) and x.get('type') == 'tool_use']
                if event.get('type') == 'result':
                    result['result_event'] = event
                    message = event.get('result')
                    if event.get('is_error') is True and isinstance(message, str):
                        result['native_error'] = {'message': message}
                        if event.get('api_error_status') is not None:
                            result['native_error']['status'] = event['api_error_status']
                    else:
                        result.pop('native_error', None)
                if on_event:
                    on_event(event, result)
        receipt = read_payload_exit(receipt_path)
        if process.poll() is None and (receipt is not None or namespace_exiting(process.pid)):
            result.update(namespace_cleanup_pending=True,cleanup_pid=process.pid,
                          exit_code=receipt['exit_code'] if receipt else None)
            if receipt:result['payload_exit'] = receipt
        else:
            result['exit_code'] = process.wait()
        error_thread.join(timeout=2)
    finally:
        if receipt_fd is not None:os.close(receipt_fd)
        timer.cancel()
        terminate()
        if codex_chatgpt and not auth_existed_before:
            try:
                if auth_target.is_file() and auth_target.stat().st_size == 0:
                    auth_target.unlink(missing_ok=True)
            except OSError:
                pass
        server.shutdown()
        server.server_close()
        socket_path.unlink(missing_ok=True)
        result.update(ended_epoch=time.time(), seconds=time.time() - started)
        if codex and result.get('result_event') and not result.get('failure'):
            try:
                from rsi_ml.native_execution import decode_native_object
                structured = decode_native_object(Path(command[command.index('-o') + 1]).read_text())
                result['result_event']['structured_output'] = structured
            except (OSError, ValueError):
                result['failure'] = 'CODEX_STRUCTURED_OUTPUT_MISSING'
        result['completed'] = bool(not result.get('failure') and result.get('exit_code') == 0 and result['result_event']
                                   and not result['result_event'].get('is_error'))
        save(evidence / 'RESULT.json', result)
    return result
