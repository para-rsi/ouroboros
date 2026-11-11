"""Pi native engine using the same frozen methods, tools and candidate protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime

from rsi_agent import bridge as common
from rsi_agent.artifacts import RunArtifacts
from rsi_skills import catalog, fingerprint, open_snapshot

PI_VERSION = '1.4.0'
STRATEGY = 'rsi-agent-pi-p008-u004-v1'
HERE = Path(__file__).resolve().parent


def implementation_identity():
    return common.framework_identity(adapter={name: common.digest(HERE / name) for name in
        ('bridge.py', 'artifacts.py', 'pi_bridge.py', 'pi_prompt.md', 'tools.py')})


def strategy_version(skills, framework, command, version):
    fixed = json.dumps([skills, framework, command, version], sort_keys=True)
    return STRATEGY + '-' + hashlib.sha256(fixed.encode()).hexdigest()[:12]


def native_environment(task, work):
    env = common.native_environment(task, work)
    for key in list(env):
        if key.startswith(('ANTHROPIC_', 'CLAUDE_')):
            env.pop(key)
    state = work / '.engine/pi-home'
    state.mkdir(exist_ok=True)
    env.update(PI_CODING_AGENT_DIR=str(state), PI_OFFLINE='1', PI_TELEMETRY='0',
               NODE_USE_ENV_PROXY='1')
    return env


def write_configuration(task, work):
    """Translate the same credential-free MCP binding, with direct tool exposure."""
    state = work / '.engine/pi-home'
    state.mkdir(parents=True, exist_ok=True)
    mcp = state / 'mcp.json'
    names = common.write_mcp_config(mcp, task, work)
    servers = common.read_json(mcp)['mcpServers'] if names else {}
    for item in task.get('task', {}).get('mcp_servers', []):
        server = servers[item['serverName']]
        server['exposure'] = 'direct'
        server['timeout'] = item.get('toolCallTimeoutMs', 300000) / 1000
        if item['transport'] == 'stdio':
            server['cwd'] = str(work)
    common.write_json(mcp, {'mcpServers': servers})
    options = dict(task.get('task', {}).get('pi_model_options', {}))
    if set(options) - {'maxTokens', 'contextWindow', 'reasoningEffort'}:
        raise ValueError('Unsupported Pi model option')
    thinking = options.pop('reasoningEffort', 'high')
    model = {'id': task['model']['name'], 'name': task['model']['name'],
             'reasoning': True, 'input': ['text'], **options}
    common.write_json(state / 'models.json', {'providers': {'rsi-task': {
        'api': 'anthropic-messages', 'baseUrl': task['model']['base_url'],
        'apiKey': '${KAGGLE_AUTO_API_KEY}', 'models': [model]}}})
    common.write_json(state / 'settings.json', {})
    return names, thinking


def has_session(directory, session_id):
    for path in directory.rglob('*.jsonl'):
        with path.open() as stream:
            header = json.loads(stream.readline())
        if header.get('type') == 'session' and header.get('id') == session_id:
            return True
    return False


class PiEvents(common.NativeEvents):
    def __init__(self, pipe, log, artifacts, checkpoint, checkpoint_path):
        super().__init__(pipe, log, artifacts)
        self.checkpoint, self.checkpoint_path = checkpoint, checkpoint_path
        self.session_seen = False
        self.final = False
        self.last_stop = None

    def consume(self, line):
        super().consume(line)
        try:
            event = json.loads(line)
        except ValueError:
            return
        kind = event.get('type')
        if kind == 'session':
            if event.get('id') != self.checkpoint['session_id']:
                raise ValueError('Pi changed the original session')
            self.session_seen = True
        elif kind == 'message_end' and event.get('message', {}).get('role') == 'assistant':
            message = event['message']
            self.last_stop = message.get('stopReason')
            usage = message.get('usage') or {}
            public = {target: usage[source] for source, target in
                      [('input', 'input_tokens'), ('output', 'output_tokens')]
                      if type(usage.get(source)) is int and usage[source] >= 0}
            if public:
                print(json.dumps({'type': 'result', 'usage': public}), flush=True)
            if self.last_stop == 'error':
                error = str(message.get('errorMessage', '')).lower()
                self.quota = any(word in error for word in ('insufficient_quota', 'budget_exhausted'))
        elif kind == 'agent_end':
            self.final = not event.get('willRetry', False)
        elif kind == 'agent_settled' and event.get('aborted'):
            self.last_stop = 'aborted'


def run(task_path, result_path, work, command, expected_version, skills_id, framework_id, skills_config):
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    result_path = Path(result_path).resolve()
    engine = work / '.engine'
    engine.mkdir(exist_ok=True)
    with (engine / 'lock').open('w') as lock:
        import fcntl
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 1
        return locked_run(task_path, result_path, work, command, expected_version,
                          skills_id, framework_id, skills_config)


def locked_run(task_path, result_path, work, command, expected_version, skills_id, framework_id, skills_config):
    process = events = artifacts = None
    best = None
    stopped = False
    task = {}
    engine = work / '.engine'

    def publish(status, error=None):
        value = {'engine_protocol_version': 1, 'run_id': task.get('run_id', 'unknown'), 'status': status}
        if best is not None:
            value['candidate'] = best
        if error:
            value['error'] = {'code': error}
        common.write_json(result_path, value)
        if artifacts:
            artifacts.refresh(status, best)

    def stop(*_):
        nonlocal stopped
        stopped = True

    handlers = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        task = common.read_json(task_path)
        if task.get('engine_protocol_version') != 1 or task['model']['protocol'] != 'anthropic-messages':
            raise ValueError('Pi task route requires Messages protocol')
        if task['strategy_version'] != strategy_version(skills_id, framework_id, command, expected_version):
            raise ValueError('Frozen strategy changed')
        instant = datetime.fromisoformat(task['deadline_at'].replace('Z', '+00:00'))
        if instant.utcoffset() is None or instant.utcoffset().total_seconds() != 0:
            raise ValueError('UTC deadline required')
        deadline = instant.timestamp()
        path = engine / 'checkpoint.json'
        resume = os.environ.get('KAGGLE_AUTO_RESUME') == '1'
        implementation = implementation_identity()
        if framework_id and implementation != framework_id:
            raise ValueError('Implementation changed')
        if resume:
            checkpoint = common.read_json(path)
            if checkpoint['task_identity'] != common.identity(task) or checkpoint['implementation'] != implementation:
                raise ValueError('Resume identity changed')
            if checkpoint['native_command'] != command or checkpoint['pi_version'] != expected_version:
                raise ValueError('Harness changed')
            for name, sha in checkpoint['files'].items():
                if common.digest(engine / 'frozen' / name) != sha:
                    raise ValueError('Frozen inputs changed')
            if result_path.exists():
                prior = common.read_json(result_path)
                best = prior.get('candidate')
                if best:
                    best = common.checked_candidate(best, work)
                if prior.get('status') == 'completed':
                    return 0
            pid = checkpoint.get('native_pid')
            if pid and common.process_identity(pid) == checkpoint.get('native_identity'):
                raise ValueError('Original process is active')
            if checkpoint.get('launched') and not has_session(engine / 'pi-home/sessions', checkpoint['session_id']):
                raise ValueError('Original Pi session is missing; do not create a replacement')
        else:
            if path.exists():
                raise ValueError('Existing task requires resume')
            if time.time() >= deadline:
                raise TimeoutError('Original deadline expired')
            manifest = common.freeze(engine / 'frozen', common.load_skills_config(skills_config))
            memory_id = common.bind_memory(engine / 'frozen', manifest, task.get('task', {}).get('research_memory'))
            checkpoint = {'task_identity': common.identity(task), 'implementation': implementation,
                          'files': manifest, 'native_command': command, 'pi_version': expected_version,
                          'session_id': str(uuid.uuid4()), 'launched': False,
                          'versions': {**common.METHOD_VERSIONS, 'M': memory_id,
                                       'harness': 'pi', 'harness_version': expected_version}}
            common.write_json(engine / 'task.json', task)
            common.write_json(path, checkpoint)
        env = native_environment(task, work)
        check = subprocess.run([*command, '--version'], env=env, cwd=work, capture_output=True,
                               text=True, timeout=min(15, max(.1, deadline - time.time())))
        if check.returncode or check.stdout.strip() != expected_version:
            raise ValueError('Installed Pi version does not match registered version')
        snapshot = open_snapshot(engine / 'frozen/library')
        if skills_id and snapshot.identity != skills_id:
            raise ValueError('Shared skill dependency changed')
        names, thinking = write_configuration(task, work)
        if names:
            # Pi otherwise reports a broken MCP server and continues without its tools.
            connected = subprocess.run([*command, 'mcp', 'list'], cwd=work, env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       timeout=min(30, max(.1, deadline - time.time())))
            (engine / 'pi-mcp-preflight.log').write_bytes(connected.stdout)
            if connected.returncode:
                publish('failed', 'MCP_CONNECTION_FAILED')
                return 1
        artifacts = RunArtifacts(work, task, checkpoint['versions'], native_log='.engine/pi.jsonl')
        prompt = (HERE / 'pi_prompt.md').read_text() + '\n任务合同：.engine/task.json。\n'
        prompt += snapshot.discover(events=engine / 'skill-events.jsonl', scope='agent', relative_to=work)
        enabled_tools = ['read', 'bash', 'edit', 'write', 'grep', 'find', 'ls']
        enabled_tools += ['mcp__' + re.sub(r'[^A-Za-z0-9_]', '_', name) + '__*' for name in sorted(names)]
        argv = [*command, '--mode', 'json', '--print', '--provider', 'rsi-task', '--model',
                task['model']['name'], '--thinking', thinking, '--no-extensions', '--no-skills',
                '--no-prompt-templates', '--no-themes', '--no-context-files',
                '--tools', ','.join(enabled_tools), '--session-id', checkpoint['session_id'],
                '--session-dir', str(engine / 'pi-home/sessions'), prompt]
        if names:
            # --no-extensions also disables Pi's built-in MCP extension.
            # Load only that built-in explicitly, leaving unrelated extensions off.
            argv[-1:-1] = ['--extension', 'builtin:mcp']
        if stopped or time.time() >= deadline:
            publish('failed', 'INTERRUPTED' if stopped else 'DEADLINE_REACHED')
            return 130 if stopped else 1
        checkpoint['launched'] = True
        common.write_json(path, checkpoint)
        publish('running')
        with (engine / 'pi.jsonl').open('a') as log:
            process = subprocess.Popen(argv, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            checkpoint.update(native_pid=process.pid, native_identity=common.process_identity(process.pid))
            common.write_json(path, checkpoint)
            events = PiEvents(process.stdout, log, artifacts, checkpoint, path)
            last = None
            while True:
                if stopped or time.time() >= deadline:
                    publish('failed', 'INTERRUPTED' if stopped else 'DEADLINE_REACHED')
                    return 130 if stopped else 1
                exited = process.poll() is not None
                events.poll(final=exited)
                artifacts.refresh()
                if events.quota:
                    publish('budget_exhausted')
                    return 0
                try:
                    raw = (engine / 'solver-result.json').read_bytes()
                    state = json.loads(raw)
                except (FileNotFoundError, ValueError):
                    raw, state = None, {}
                if raw != last or exited:
                    if state.get('candidate') is not None:
                        best = common.checked_candidate(state['candidate'], work)
                        publish('running')
                    last = raw
                if exited:
                    if (process.returncode == 0 and events.session_seen and events.final
                            and events.last_stop not in ('error', 'aborted')
                            and state.get('status') == 'completed' and best is not None):
                        publish('completed')
                        return 0
                    publish('failed', 'PI_NATIVE_FAILED')
                    return 1
                time.sleep(.2)
    except Exception:
        publish('failed', 'PI_BRIDGE_FAILED')
        return 1
    finally:
        if process is not None:
            common.stop_tree(process)
        if events:
            events.close()
        if artifacts:
            if artifacts.status == 'running':
                artifacts.refresh('interrupted', best)
            artifacts.event('engine.stopped', {'status': artifacts.status})
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-engine-config', type=Path)
    parser.add_argument('--pi-command', default='["pi"]', help='Native Pi argv as JSON')
    parser.add_argument('--pi-version', default=PI_VERSION)
    parser.add_argument('--skills-config', type=Path)
    parser.add_argument('--skills-fingerprint')
    parser.add_argument('--framework-fingerprint')
    for key in ('task', 'result', 'workspace'):
        parser.add_argument('--' + key, type=Path, default=os.environ.get('KAGGLE_AUTO_' + key.upper()))
    args = parser.parse_args()
    command = json.loads(args.pi_command)
    if not isinstance(command, list) or not command or not all(isinstance(x, str) and x for x in command):
        parser.error('--pi-command must be a nonempty argv list')
    if args.write_engine_config:
        config_path = args.skills_config or (common.DEFAULT_SKILLS_CONFIG if common.DEFAULT_SKILLS_CONFIG.is_file() else None)
        config = common.load_skills_config(config_path)
        sid = fingerprint(catalog(source=config['library_path']))
        fid = implementation_identity()
        engine_command = [sys.executable, '-I', '-m', 'rsi_agent.pi_bridge', '--pi-command', json.dumps(command),
                          '--pi-version', args.pi_version, '--skills-fingerprint', sid, '--framework-fingerprint', fid]
        if config_path is not None:
            engine_command += ['--skills-config', str(config_path.resolve())]
        common.write_json(args.write_engine_config, {'name': 'rsi-agent',
            'strategy_version': strategy_version(sid, fid, command, args.pi_version),
            'command': engine_command, 'protocols': ['anthropic-messages']})
        return 0
    if not all((args.task, args.result, args.workspace)):
        parser.error('Supply task/result/workspace')
    return run(args.task, args.result, args.workspace, command, args.pi_version,
               args.skills_fingerprint, args.framework_fingerprint, args.skills_config)


if __name__ == '__main__':
    raise SystemExit(main())
