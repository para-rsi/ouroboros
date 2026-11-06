#!/usr/bin/env python3
"""RSI Agent / Claude Code adapter for kaggle-auto engine protocol v1 (stdlib)."""
import argparse
import codecs
import fcntl
import hashlib
from importlib.resources import files
import json
import os
import selectors
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime
import uuid

from rsi_agent.artifacts import RunArtifacts

from rsi_skills import catalog as skills_catalog, fingerprint, install as install_skills, load_config, open_snapshot

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STRATEGY = 'rsi-agent-p0071-u004-v4'
DEFAULT_SKILLS_CONFIG = ROOT / 'skills-config.json'


def load_skills_config(value=None):
    """Use the checkout pin when present, otherwise the installed dependency."""
    if value is None:
        value = DEFAULT_SKILLS_CONFIG if DEFAULT_SKILLS_CONFIG.is_file() else {
            'library_path': str(files('rsi_skills')), 'selection': 'auto'}
    return load_config(value)


class NativeEvents:
    """Relay only structured usage/quota facts; redact the private native log."""
    def __init__(self, pipe, log, artifacts=None, required_mcp=()):
        self.selector = selectors.DefaultSelector()
        self.selector.register(pipe, selectors.EVENT_READ)
        self.pipe, self.log = pipe, log
        self.decoder = codecs.getincrementaldecoder('utf-8')('replace')
        self.pending = ''
        self.quota = False
        self.artifacts = artifacts
        self.required_mcp = set(required_mcp)
        self.mcp_ready = not self.required_mcp
        self.mcp_failed = False

    def consume(self, line):
        key = os.environ['KAGGLE_AUTO_API_KEY']
        for secret in sorted({key, json.dumps(key)[1:-1], json.dumps(key, ensure_ascii=False)[1:-1]}, key=len, reverse=True):
            line = line.replace(secret, '[REDACTED]')
        self.log.write(line + '\n')
        self.log.flush()
        if self.artifacts:
            self.artifacts.event('native.output', {'text':line})
        try:
            event = json.loads(line)
            if self.required_mcp and event.get('type') == 'system' and event.get('subtype') == 'init':
                connected = {item['name'] for item in event.get('mcp_servers', []) if item.get('status') == 'connected'}
                self.mcp_ready = self.required_mcp <= connected
                self.mcp_failed = not self.mcp_ready
            if event.get('type') != 'result':
                return
            public = {'type': 'result'}
            error = event.get('error', {})
            if isinstance(error, dict) and {error.get('code'), error.get('type')} & {'insufficient_quota', 'budget_exhausted'}:
                self.quota = True
                public['error'] = {'code': 'budget_exhausted'}
            usage = event.get('usage', {})
            if isinstance(usage, dict):
                public['usage'] = {k: usage[k] for k in ('input_tokens', 'output_tokens')
                                   if type(usage.get(k)) is int and usage[k] >= 0}
            print(json.dumps(public), flush=True)
        except (ValueError, AttributeError, TypeError):
            pass

    def poll(self, final=False):
        while self.selector.select(timeout=0):
            block = os.read(self.pipe.fileno(), 65536)
            if not block:
                self.selector.unregister(self.pipe)
                break
            self.pending += self.decoder.decode(block)
            while '\n' in self.pending:
                line, self.pending = self.pending.split('\n', 1)
                self.consume(line)
        if final:
            self.pending += self.decoder.decode(b'', final=True)
        if final and self.pending:
            self.consume(self.pending)
            self.pending = ''

    def close(self):
        self.selector.close()
        self.pipe.close()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(task):
    return hashlib.sha256(json.dumps(task, sort_keys=True, allow_nan=False).encode()).hexdigest()


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] if fields[0] != 'Z' else None
    except (OSError, IndexError):
        return None


def framework_sources():
    methods = Path(str(files('rsi_agent.methods')))
    memory = Path(str(files('rsi_agent.memory')))
    sources = [(p, Path('skills') / p.relative_to(methods))
               for p in sorted((methods / 'rsi-agent').rglob('*.md'))]
    sources += [(p, Path('memory') / p.relative_to(memory)) for p in sorted(memory.rglob('*.md'))]
    sources += [(HERE / name, Path('integrations/kaggle-auto') / name)
                for name in ('README.md', 'dsh.md', 'prompt.md', 'dsh_prompt.md', 'engine.example.json')]
    return sources


def framework_identity(manifest=None, adapter=None):
    if manifest is None:
        manifest = {str(relative): digest(source) for source, relative in framework_sources()}
    manifest = {name: sha for name, sha in manifest.items() if not name.startswith('library/')}
    adapter = adapter or {name: digest(HERE / name) for name in ('bridge.py', 'prompt.md', 'artifacts.py', 'tools.py')}
    return hashlib.sha256(json.dumps({'files': manifest, 'adapter': adapter}, sort_keys=True).encode()).hexdigest()


def strategy_version(skills=None, framework=None):
    if framework:
        return STRATEGY + '-' + hashlib.sha256((str(skills) + framework).encode()).hexdigest()[:12]
    return STRATEGY + ('-' + skills[:12] if skills else '')


def freeze(directory, skills_config=None):
    """Freeze framework policy/experience separately from the shared skill dependency."""
    manifest = {}
    for source, relative in framework_sources():
        if source.is_symlink():
            raise ValueError('Invalid method source')
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        manifest[str(relative)] = digest(target)
    config = load_skills_config(skills_config)
    snapshot = install_skills(directory / 'library', source=config['library_path'])
    for path in sorted(snapshot.root.rglob('*')):
        if path.is_file():
            manifest[str(path.relative_to(directory))] = digest(path)
    return manifest


def bind_memory(directory, manifest, memory):
    """Install only the explicitly approved researcher view into fresh frozen inputs."""
    if not memory:
        return 'm000'
    source = Path(memory['path']).resolve()
    if not (source / 'INDEX.md').is_file():
        raise ValueError('Explicit memory view requires INDEX.md')
    target = directory / 'memory'
    shutil.rmtree(target)
    target.mkdir()
    for key in list(manifest):
        if key.startswith('memory/'):
            del manifest[key]
    for path in source.rglob('*'):
        if path.is_symlink():
            raise ValueError('Memory view must contain regular Markdown files')
        if path.is_file():
            if path.suffix != '.md':
                raise ValueError('Pass a researcher memory view, not history/model artifacts')
            output = target / path.relative_to(source)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, output)
            manifest[str(output.relative_to(directory))] = digest(output)
    return memory['version']


def write_mcp_config(path, task, work):
    servers = {}
    for item in task.get('task', {}).get('mcp_servers', []):
        if set(item) - {'serverName', 'transport', 'command', 'args', 'cwd', 'url', 'toolCallTimeoutMs'}:
            raise ValueError('Use credential-free MCP connection metadata')
        if item.get('transport') == 'stdio':
            if Path(item.get('cwd', work)).resolve() != work:
                raise ValueError('CC stdio MCP inherits the task workspace')
            config = {'type': 'stdio', 'command': item['command'], 'args': item.get('args', [])}
        elif item.get('transport') in ('http', 'streamable-http'):
            config = {'type': 'http', 'url': item['url']}
        else:
            raise ValueError('Unsupported MCP transport')
        servers[item['serverName']] = config
    if servers:
        write_json(path, {'mcpServers': servers})
    return set(servers)


def checked_candidate(candidate, work):
    """Freeze file bytes before publication; research evidence remains agent-owned."""
    if not isinstance(candidate, dict) or not isinstance(candidate.get('validation'), dict) or not candidate['validation']:
        raise ValueError('Missing validation')
    # Round trip rejects NaN and prevents callers from mutating published evidence.
    result = json.loads(json.dumps(candidate, allow_nan=False))
    kind = result.setdefault('type', 'file')
    if kind == 'notebook':
        operation, name = result.get('operation_id'), result.get('filename')
        if not isinstance(operation, str) or not operation or not isinstance(name, str) or not name or name in {'.', '..'} or Path(name).name != name:
            raise ValueError('Invalid notebook candidate')
        return result
    if kind != 'file':
        raise ValueError('Invalid candidate type')
    relative = Path(result['path'])
    source = (work / relative).resolve()
    if relative.is_absolute() or not source.is_relative_to(work) or not source.is_file():
        raise ValueError('Candidate outside workspace or missing')
    directory = work / '.engine/candidates'
    directory.mkdir(exist_ok=True)
    if source.parent == directory and source.stem != digest(source):
        raise ValueError('Frozen candidate was modified')
    before = source.stat()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            with source.open('rb') as incoming:
                shutil.copyfileobj(incoming, stream)
            stream.flush()
            os.fsync(stream.fileno())
        after = source.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError('Candidate changed during publication')
        target = directory / (digest(temporary) + source.suffix)
        if not target.exists():
            os.replace(temporary, target)
            target.chmod(0o400)
        elif digest(target) != digest(temporary):
            raise ValueError('Frozen candidate was modified')
        result['path'] = str(target.relative_to(work))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return result


def native_environment(task, work):
    allowed = {'PATH', 'LANG', 'TZ', 'TMPDIR', 'LD_LIBRARY_PATH',
               'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy',
               'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY'}
    env = {k: v for k, v in os.environ.items()
           if k in allowed or k.startswith(('CUDA_', 'NVIDIA_', 'OMP_', 'MKL_', 'OPENBLAS_', 'LC_', 'KAGGLE_AUTO_'))}
    # Never pass the private outer request (contains platform credentials) to Claude.
    env.pop('KAGGLE_AUTO_REQUEST', None)
    home = work / '.engine/home'
    home.mkdir(exist_ok=True)
    env.update(HOME=str(home), ANTHROPIC_API_KEY=os.environ['KAGGLE_AUTO_API_KEY'],
               ANTHROPIC_BASE_URL=task['model']['base_url'], ANTHROPIC_MODEL=task['model']['name'],
               ANTHROPIC_SMALL_FAST_MODEL=task['model']['name'],
               CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1')
    for tier in ('HAIKU', 'SONNET', 'OPUS'):
        env[f'ANTHROPIC_DEFAULT_{tier}_MODEL'] = task['model']['name']
    return env


def stop_tree(process):
    """Linux deployment: terminate native descendants without leaving the outer group."""
    parents = {}
    for status in Path('/proc').glob('[0-9]*/status'):
        try:
            ppid = next(line for line in status.read_text().splitlines() if line.startswith('PPid:'))
            parents[int(status.parent.name)] = int(ppid.split()[1])
        except (OSError, StopIteration, ValueError):
            continue
    descendants = {process.pid}
    while True:
        expanded = descendants | {pid for pid, parent in parents.items() if parent in descendants}
        if expanded == descendants:
            break
        descendants = expanded
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in descendants:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            time.sleep(0.3)
    process.wait()


def run(task_path, result_path, work, executable='claude', skills_fingerprint=None, framework_fingerprint=None, skills_config=None):
    work = work.resolve()
    result_path = result_path.resolve()
    engine = work / '.engine'
    engine.mkdir(parents=True, exist_ok=True)
    with (engine / 'lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 1  # Do not overwrite a live invocation's result.
        return run_locked(task_path, result_path, work, executable, skills_fingerprint, framework_fingerprint, skills_config)


def run_locked(task_path, result_path, work, executable, skills_fingerprint=None, framework_fingerprint=None, skills_config=None):
    engine = work / '.engine'
    best = None
    artifacts = None

    def publish(status, error=None):
        value = {'engine_protocol_version': 1, 'status': status}
        if best is not None:
            value['candidate'] = best
        if error:
            value['error'] = {'code': error}
        write_json(result_path, value)
        if artifacts:
            artifacts.event('candidate.published' if best else 'engine.status', value)
            artifacts.refresh(status, best)

    process = None
    stopped = False

    def on_stop(*_):
        nonlocal stopped
        stopped = True

    handlers = {sig: signal.signal(sig, on_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        task = read_json(task_path)
        if type(task['engine_protocol_version']) is not int or task['engine_protocol_version'] != 1:
            raise ValueError('Unsupported engine protocol')
        strategy = strategy_version(skills_fingerprint, framework_fingerprint)
        if task['model']['protocol'] != 'anthropic-messages' or task['strategy_version'] != strategy:
            raise ValueError('Unsupported configuration')
        instant = datetime.fromisoformat(task['deadline_at'].replace('Z', '+00:00'))
        if instant.utcoffset() is None or instant.utcoffset().total_seconds() != 0:
            raise ValueError('Deadline must be UTC')
        deadline = instant.timestamp()
        checkpoint_path = engine / 'checkpoint.json'
        resume = os.environ.get('KAGGLE_AUTO_RESUME', '0') == '1'
        code = {name: digest(HERE / name) for name in ('bridge.py', 'prompt.md', 'artifacts.py', 'tools.py')}
        if resume:
            checkpoint = read_json(checkpoint_path)  # Missing checkpoint must not restart experiments.
            if skills_config is not None and load_config(skills_config) != checkpoint.get('skills_config'):
                raise ValueError('Skill configuration changed since the run started')
            if checkpoint['task_sha256'] != identity(task) or checkpoint['adapter_sha256'] != code:
                raise ValueError('Resume identity changed')
            for name, expected in checkpoint['files'].items():
                if digest(engine / 'frozen' / name) != expected:
                    raise ValueError('Frozen method changed')
            if result_path.exists():
                previous = read_json(result_path)
                best = previous.get('candidate')
                if best is not None:
                    best = checked_candidate(best, work)
                if previous['status'] == 'completed':
                    return 0
        else:
            if checkpoint_path.exists():
                raise ValueError('Existing run requires resume')
            if deadline <= time.time():
                publish('failed', 'DEADLINE_REACHED')
                return 1
            config = load_skills_config(skills_config)
            manifest = freeze(engine / 'frozen', config)
            framework = framework_identity(manifest, code)
            memory_id = bind_memory(engine / 'frozen', manifest, task.get('task', {}).get('research_memory'))
            checkpoint = {'skills_config': config, 'task_sha256': identity(task), 'adapter_sha256': code,
                          'framework_sha256': framework,
                          'session_id': str(uuid.uuid4()), 'launched': False,
                          'versions': {'skill': '0.6.1-candidate', 'P': 'p007.1-candidate', 'U': 'u004-candidate', 'M': memory_id, 'harness': 'claude-code'},
                          'files': manifest}
            write_json(engine / 'task.json', task)
            write_json(checkpoint_path, checkpoint)
        snapshot = open_snapshot(engine / 'frozen/library')
        if skills_fingerprint and snapshot.identity != skills_fingerprint:
            raise ValueError('Shared skill dependency differs from engine configuration')
        if framework_fingerprint and checkpoint['framework_sha256'] != framework_fingerprint:
            raise ValueError('Main Agent policy differs from engine configuration')
        if deadline <= time.time():
            publish('failed', 'DEADLINE_REACHED')
            return 1
        native_pid = checkpoint.get('native_pid')
        if native_pid and checkpoint.get('native_identity') is not None and process_identity(native_pid) == checkpoint['native_identity']:
            raise ValueError('Original native job is still running')
        artifacts = RunArtifacts(work, task, {'methods':checkpoint['versions'], 'adapter_sha256':code,
                                              'framework_sha256':checkpoint['framework_sha256'],
                                              'skills_sha256':snapshot.identity})
        env = native_environment(task, work)
        required_mcp = write_mcp_config(engine / 'mcp.json', task, work)
        if required_mcp:
            env['MCP_TOOL_TIMEOUT'] = str(max(item.get('toolCallTimeoutMs', 300000) for item in task['task']['mcp_servers']))
        prompt = (HERE / 'prompt.md').read_text(encoding='utf-8')
        prompt += '\n当前任务合同以 .engine/task.json 为准。恢复时沿用原会话与现有工作。'
        prompt += '\n' + snapshot.discover(events=engine / 'skill-events.jsonl', scope='agent', relative_to=work)
        argv = [executable, '--bare', '-p', prompt, '--model', task['model']['name'],
                '--permission-mode', 'bypassPermissions', '--output-format', 'stream-json',
                '--verbose', '--setting-sources', '', '--strict-mcp-config',
                '--session-id' if not checkpoint['launched'] else '--resume', checkpoint['session_id']]
        if required_mcp:
            argv += ['--mcp-config', str(engine / 'mcp.json')]
        # Persist intent before launch: an ambiguous crash requires native resume, never replay.
        checkpoint['launched'] = True
        write_json(checkpoint_path, checkpoint)
        publish('running')
        native_path = engine / 'solver-result.json'
        last = None
        with (engine / 'claude.jsonl').open('a', encoding='utf-8') as log:
            process = subprocess.Popen(argv, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            checkpoint.update(native_pid=process.pid, native_identity=process_identity(process.pid))
            write_json(checkpoint_path, checkpoint)
            events = NativeEvents(process.stdout, log, artifacts, required_mcp=required_mcp)
            while True:
                if stopped:
                    return 130
                if time.time() >= deadline:
                    publish('failed', 'DEADLINE_REACHED')
                    return 1
                exited = process.poll() is not None
                events.poll(final=exited)
                artifacts.refresh()
                if events.mcp_failed:
                    publish('failed', 'MCP_UNAVAILABLE')
                    return 1
                if events.quota:
                    publish('budget_exhausted')
                    return 0
                try:
                    raw = native_path.read_bytes()
                    state = json.loads(raw)
                except (FileNotFoundError, json.JSONDecodeError):
                    state, raw = {}, None
                # Accept a final candidate only after the native process has exited.
                if raw != last or exited:
                    if state.get('candidate') is not None:
                        best = checked_candidate(state['candidate'], work)
                        if time.time() >= deadline or stopped:
                            return 130 if stopped else 1
                        publish('running')
                    last = raw
                if exited:
                    if process.returncode == 0 and events.mcp_ready and state.get('status') == 'completed' and best is not None:
                        publish('completed')
                        return 0
                    publish('failed', 'NATIVE_ENGINE_FAILED')
                    return 1
                time.sleep(0.2)
    except Exception:
        publish('failed', 'RSI_BRIDGE_FAILED')  # Never serialize keys/backend exceptions.
        return 1
    finally:
        if process is not None:
            stop_tree(process)
            if 'events' in locals():
                events.close()
        if artifacts:
            if artifacts.status == 'running':
                artifacts.refresh('interrupted', best)
            artifacts.event('engine.stopped', {'status':artifacts.status})
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-engine-config', type=Path, help='Write a local descriptor with absolute paths and exit')
    for name in ('task', 'result', 'workspace'):
        parser.add_argument('--' + name, type=Path, default=os.environ.get('KAGGLE_AUTO_' + name.upper()))
    parser.add_argument('--claude', default='claude', help='Claude Code executable (also used by offline tests)')
    parser.add_argument('--skills-config', type=Path, help='Framework-owned complete library configuration')
    parser.add_argument('--skills-fingerprint', help='Exact shared dependency identity fixed by generated configuration')
    parser.add_argument('--framework-fingerprint', help='Exact main Agent, experience view and adapter identity')
    args = parser.parse_args()
    if args.write_engine_config:
        config_path = args.skills_config or (DEFAULT_SKILLS_CONFIG if DEFAULT_SKILLS_CONFIG.is_file() else None)
        config = load_skills_config(config_path)
        dependency = fingerprint(skills_catalog(source=config['library_path']))
        framework = framework_identity()
        command = [sys.executable, '-I', str(Path(__file__).resolve()), '--skills-fingerprint', dependency,
                   '--framework-fingerprint', framework, '--claude', args.claude]
        if config_path is not None:
            command += ['--skills-config', str(config_path.resolve())]
        write_json(args.write_engine_config, {'name': 'rsi-agent', 'strategy_version': strategy_version(dependency, framework),
                   'command': command,
                   'protocols': ['anthropic-messages']})
        return 0
    if not all((args.task, args.result, args.workspace)):
        parser.error('Supply task, result and workspace paths')
    return run(args.task, args.result, args.workspace, args.claude, args.skills_fingerprint, args.framework_fingerprint, args.skills_config)


if __name__ == '__main__':
    raise SystemExit(main())
