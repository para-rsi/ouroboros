#!/usr/bin/env python3
"""RSI Agent / Claude Code adapter for kaggle-auto engine protocol v1 (stdlib)."""
import argparse
import codecs
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.resources import files
import json
import math
import os
import re
import selectors
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
import uuid

from rsi_agent.artifacts import RunArtifacts

from rsi_skills import catalog as skills_catalog, fingerprint, install as install_skills, load_config, open_snapshot

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STRATEGY = 'rsi-agent-p010-u004-v1'
METHOD_VERSIONS = {'skill': '0.7.2-candidate', 'P': 'p010-candidate', 'U': 'u004-candidate'}
DEFAULT_SKILLS_CONFIG = ROOT / 'skills-config.json'


def transport_interrupted(text):
    text = str(text).lower()
    if (any(word in text for word in ('insufficient_quota','usage limit','额度不足',
            'authentication','invalid_api_key','invalid api key','refresh token was revoked')) or
            re.search(r'\b(401|403|429)\b',text)):
        return False
    return any(word in text for word in ('econnreset','connection dropped','connection reset by peer',
        'stream disconnected','stream closed before response.completed','error sending request'))
HANDOFF_PROMPT = ('上一回合正常退出，但交付状态仍为running。现在只做收尾：'
                  '先核对现有产物、检查点和本任务已有后台作业，不重复启动作业；'
                  '不开展新实验、训练或选型，不修改候选预测。'
                  '确认已经完成就将.engine/solver-result.json原子写为completed；'
                  '未完成就如实写failed并保留已有候选与未完成原因。原截止不变。')


def load_skills_config(value=None):
    """Use the checkout pin when present, otherwise the installed dependency."""
    if value is None:
        value = DEFAULT_SKILLS_CONFIG if DEFAULT_SKILLS_CONFIG.is_file() else {
            'library_path': str(files('rsi_skills')), 'selection': 'auto'}
    return load_config(value)


def output_token_rejection(event):
    """Recognize the concrete provider limit error, without storing prompt/error text."""
    if event.get('api_error_status') != 400:
        return None
    text = json.dumps({name: event.get(name) for name in ('result', 'errors', 'error')})
    match = re.search(r'max_tokens.*?expected a value\s*<=\s*(\d+),\s*but got\s*(\d+)',
                      text, re.I | re.S)
    if not match:
        return None
    allowed, requested = map(int, match.groups())
    return {'requested': requested, 'allowed': allowed} if 0 < allowed < requested else None


def cc_output_tokens(task):
    options = task.get('task', {}).get('cc_model_options', {})
    if not isinstance(options, dict) or set(options) - {'maxTokens'}:
        raise ValueError('Unsupported CC model option')
    value = options.get('maxTokens',8192)
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError('CC maxTokens must be a positive integer')
    return value


class NativeEvents:
    """Relay only structured usage/quota facts; redact the private native log."""
    def __init__(self, pipe, log, artifacts=None, required_mcp=()):
        self.selector = selectors.DefaultSelector()
        self.selector.register(pipe, selectors.EVENT_READ)
        self.pipe, self.log = pipe, log
        self.decoder = codecs.getincrementaldecoder('utf-8')('replace')
        self.pending = ''
        self.quota = False
        self.failure = None
        self.artifacts = artifacts
        self.required_mcp = set(required_mcp)
        self.mcp_ready = not self.required_mcp
        self.mcp_failed = False
        self.output_token_rejection = None
        self.native_version = None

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
            if event.get('type') == 'system' and event.get('subtype') == 'init':
                self.native_version = event.get('claude_code_version')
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
            elif error or event.get('is_error'):
                text = json.dumps(error or {name: event.get(name) for name in ('result', 'errors')}, ensure_ascii=False).lower()
                if any(word in text for word in ('insufficient_quota', 'usage limit', '额度不足')):
                    self.quota = True
                    public['error'] = {'code': 'budget_exhausted'}
                elif any(word in text for word in ('authentication_error', 'authentication failed', 'invalid_api_key', 'invalid api key', 'refresh token was revoked')) or re.search(r'\b401\b', text):
                    self.failure = 'AUTHENTICATION_FAILED'
                    public['error'] = {'code': self.failure}
                elif transport_interrupted(text):
                    self.failure = 'PROVIDER_TRANSPORT_INTERRUPTED'
                    public['error'] = {'code': self.failure, 'resumable': True}
                else:
                    self.failure = 'PROVIDER_REQUEST_FAILED'
                    self.output_token_rejection = output_token_rejection(event)
                    if self.output_token_rejection:
                        public['provider_rejection'] = {**self.output_token_rejection, 'http_status': 400}
                    else:
                        public['error'] = {'code': self.failure}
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
                for name in ('task-guide.md', 'prompt.md', 'dsh_prompt.md')]
    return sources


def framework_identity(manifest=None, adapter=None):
    if manifest is None:
        manifest = {str(relative): digest(source) for source, relative in framework_sources()}
    manifest = {name: sha for name, sha in manifest.items() if not name.startswith('library/')}
    adapter = adapter or {name: digest(HERE / name) for name in ('bridge.py', 'prompt.md', 'artifacts.py', 'tools.py')}
    return hashlib.sha256(json.dumps({'files': manifest, 'adapter': adapter}, sort_keys=True).encode()).hexdigest()


def execution_policy(stop_policy, delivery_reserve_seconds):
    if stop_policy not in ('agent-decides', 'fixed-deadline'):
        raise ValueError('Unknown research stop policy')
    reserve = float(delivery_reserve_seconds)
    if not math.isfinite(reserve) or reserve < 0:
        raise ValueError('Use a finite nonnegative delivery reserve')
    if stop_policy == 'fixed-deadline' and reserve <= 0:
        raise ValueError('Fixed-deadline research requires reserved delivery time')
    if stop_policy == 'agent-decides' and reserve:
        raise ValueError('Delivery reserve is for fixed-deadline comparisons')
    return reserve


def strategy_version(skills=None, framework=None, stop_policy='agent-decides', delivery_reserve_seconds=0):
    reserve = execution_policy(stop_policy, delivery_reserve_seconds)
    if framework:
        value = STRATEGY + '-' + hashlib.sha256((str(skills) + framework).encode()).hexdigest()[:12]
    else:
        value = STRATEGY + ('-' + skills[:12] if skills else '')
    return value + (f'-fixed-deadline-r{reserve:g}' if stop_policy == 'fixed-deadline' else '')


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
    output_tokens = cc_output_tokens(task)
    if output_tokens is not None:
        env['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] = str(output_tokens)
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
    if process.poll() is not None and len(descendants) == 1:
        process.wait()
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        signaled = False
        for pid in descendants:
            try:
                os.kill(pid, sig)
                signaled = True
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM and signaled:
            time.sleep(0.3)
    process.wait()


def run(task_path, result_path, work, executable='claude', skills_fingerprint=None, framework_fingerprint=None, skills_config=None, stop_policy='agent-decides', delivery_reserve_seconds=0):
    work = work.resolve()
    result_path = result_path.resolve()
    engine = work / '.engine'
    engine.mkdir(parents=True, exist_ok=True)
    with (engine / 'lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 1  # Do not overwrite a live invocation's result.
        return run_locked(task_path, result_path, work, executable, skills_fingerprint, framework_fingerprint, skills_config, stop_policy, delivery_reserve_seconds)


def run_locked(task_path, result_path, work, executable, skills_fingerprint=None, framework_fingerprint=None, skills_config=None, stop_policy='agent-decides', delivery_reserve_seconds=0):
    engine = work / '.engine'
    best = None
    artifacts = None
    previous = {}
    research_window_complete = False
    completion_reason = None

    def publish(status, error=None):
        value = {'engine_protocol_version': 1, 'status': status}
        if best is not None:
            value['candidate'] = best
        if error:
            value['error'] = {'code': error}
            if error == 'PROVIDER_TRANSPORT_INTERRUPTED':
                value['error']['resumable'] = True
        write_json(result_path, value)
        if artifacts:
            if status in ('completed','failed','budget_exhausted'):
                artifacts.record_plan(checkpoint,{'status':status,'reason':error or completion_reason},best,'host_status')
                write_json(engine/'checkpoint.json',checkpoint)
            artifacts.event('candidate.published' if best else 'engine.status', value)
            artifacts.refresh(status, best)
            write_json(engine / 'research-window.json', {
                'policy': stop_policy, 'original_deadline_at': task['deadline_at'],
                'research_deadline_epoch': deadline, 'delivery_reserve_seconds': reserve,
                'state': 'running' if status == 'running' else 'completed' if status == 'completed' and (stop_policy == 'agent-decides' or research_window_complete) else 'interrupted',
                'research_window_completed': research_window_complete,
                'candidate_available': best is not None,
                'native_invocations': checkpoint.get('native_invocations', 0),
                'reason': error or completion_reason or ('research_deadline_reached' if status == 'completed' and research_window_complete else 'agent_completed' if status == 'completed' else None)})

    process = None
    stopped = False

    def on_stop(*_):
        nonlocal stopped
        stopped = True

    handlers = {sig: signal.signal(sig, on_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        task = read_json(task_path)
        if task['task'].get('research_objective')=='exceed_public_frontier' and stop_policy!='fixed-deadline':
            raise ValueError('Tasks targeting the public frontier require a fixed-deadline engine descriptor')
        reserve = execution_policy(stop_policy, delivery_reserve_seconds)
        if type(task['engine_protocol_version']) is not int or task['engine_protocol_version'] != 1:
            raise ValueError('Unsupported engine protocol')
        strategy = strategy_version(skills_fingerprint, framework_fingerprint, stop_policy, reserve)
        if task['model']['protocol'] != 'anthropic-messages' or task['strategy_version'] != strategy:
            raise ValueError('Unsupported configuration')
        instant = datetime.fromisoformat(task['deadline_at'].replace('Z', '+00:00'))
        if instant.utcoffset() is None or instant.utcoffset().total_seconds() != 0:
            raise ValueError('Deadline must be UTC')
        if reserve and reserve >= task['budget']['time_limit_seconds']:
            raise ValueError('Delivery reserve exhausts the original task budget')
        deadline = instant.timestamp() - reserve
        checkpoint_path = engine / 'checkpoint.json'
        resume = os.environ.get('KAGGLE_AUTO_RESUME', '0') == '1'
        code = {name: digest(HERE / name) for name in ('bridge.py', 'prompt.md', 'artifacts.py', 'tools.py')}
        if resume:
            checkpoint = read_json(checkpoint_path)  # Missing checkpoint must not restart experiments.
            if skills_config is not None and load_config(skills_config) != checkpoint.get('skills_config'):
                raise ValueError('Skill configuration changed since the run started')
            if checkpoint['task_sha256'] != identity(task) or checkpoint['adapter_sha256'] != code:
                raise ValueError('Resume identity changed')
            if checkpoint['research_stop_policy'] != stop_policy or checkpoint['delivery_reserve_seconds'] != reserve:
                raise ValueError('Research stop policy changed since startup')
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
                          'session_id': str(uuid.uuid4()), 'launched': False, 'native_invocations': 0,
                          'research_stop_policy': stop_policy, 'delivery_reserve_seconds': reserve,
                          'versions': {**METHOD_VERSIONS, 'M': memory_id, 'harness': 'claude-code'},
                          'files': manifest}
            write_json(engine / 'task.json', task)
            write_json(checkpoint_path, checkpoint)
        snapshot = open_snapshot(engine / 'frozen/library')
        if skills_fingerprint and snapshot.identity != skills_fingerprint:
            raise ValueError('Shared skill dependency differs from engine configuration')
        if framework_fingerprint and checkpoint['framework_sha256'] != framework_fingerprint:
            raise ValueError('Main Agent policy differs from engine configuration')
        native_pid = checkpoint.get('native_pid')
        if native_pid and checkpoint.get('native_identity') is not None and process_identity(native_pid) == checkpoint['native_identity']:
            raise ValueError('Original native job is still running')
        artifacts = RunArtifacts(work, task, {'methods':checkpoint['versions'], 'adapter_sha256':code,
                                              'framework_sha256':checkpoint['framework_sha256'],
                                              'skills_sha256':snapshot.identity})
        if deadline <= time.time():
            if stop_policy == 'fixed-deadline' and best is not None:
                # Resume after research cutoff can deliver the existing checkpoint;
                # an earlier provider failure must remain a failed study.
                if previous.get('status') in ('failed', 'budget_exhausted'):
                    publish(previous['status'], previous.get('error', {}).get('code') or 'RESEARCH_INTERRUPTED')
                    return 0 if previous['status'] == 'budget_exhausted' else 1
                completion_reason = 'RESUMED_AFTER_RESEARCH_CUTOFF'
                publish('completed')
                return 0
            publish('failed', 'DEADLINE_REACHED')
            return 1
        env = native_environment(task, work)
        recovery = checkpoint.get('output_token_recovery')
        if recovery:
            configured = cc_output_tokens(task)
            env['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] = str(min(configured, recovery['allowed'])
                                                       if configured else recovery['allowed'])
        required_mcp = write_mcp_config(engine / 'mcp.json', task, work)
        if required_mcp:
            env['MCP_TOOL_TIMEOUT'] = str(max(item.get('toolCallTimeoutMs', 300000) for item in task['task']['mcp_servers']))
        prompt = (HERE / 'prompt.md').read_text(encoding='utf-8')
        prompt += '\n当前任务合同以 .engine/task.json 为准。恢复时沿用原会话与现有工作。'
        if stop_policy == 'fixed-deadline':
            prompt += ('\n这是固定时长对照。研究截止为 UTC ' + datetime.fromtimestamp(deadline, timezone.utc).isoformat() +
                       '，交付预留已从原总截止扣除。保存候选或一次正常回合结束均不关闭研究窗口；正常退出后宿主将续接同一会话。'
                       '自主结束低收益路线并研究其他有依据的方向，不重复已完成工作填时间。保留最好有效候选，新版本用新路径；'
                       '不要仅因局部实验不涨分提前收工。认证、配额或接口硬故障如实记录，由宿主单列中断，不重新计算预算。')
        else:
            prompt += '\n本任务允许依据证据自主完成；有效候选与最终状态按原合同交付。'
        prompt += '\n' + snapshot.discover(events=engine / 'skill-events.jsonl', scope='agent', relative_to=work)
        if checkpoint.get('handoff_recovery'):
            prompt = HANDOFF_PROMPT
        native_path = engine / 'solver-result.json'
        while True:
            if stopped:
                publish('failed', 'INTERRUPTED')
                return 130
            if time.time() >= deadline:
                research_window_complete = stop_policy == 'fixed-deadline' and best is not None
                publish('completed' if stop_policy == 'fixed-deadline' and best is not None else 'failed',
                        None if stop_policy == 'fixed-deadline' and best is not None else 'DEADLINE_REACHED')
                return 0 if stop_policy == 'fixed-deadline' and best is not None else 1
            launch_prompt=prompt
            from rsi_agent import tools
            if 'resources' in tools.read(work/'control/BASELINE_SUPPORT.json').get('tool_capabilities',[]):
                response=tools.request(work,'resources',{'action':'status'})
                if response.get('status')!='ready':
                    raise RuntimeError('Host resource facts unavailable; inspect RESOURCE_RESPONSE.json')
                for suffix in ('json','md'):
                    shutil.copyfile(work/('control/RESOURCE_CONTEXT.'+suffix),
                        engine/('resource-context-'+str(checkpoint['native_invocations']+1)+'.'+suffix))
                launch_prompt+='\n\n'+(work/'control/RESOURCE_CONTEXT.md').read_text()
            argv = [executable, '--bare', '-p', launch_prompt, '--model', task['model']['name'],
                    '--permission-mode', 'bypassPermissions', '--output-format', 'stream-json',
                    '--verbose', '--setting-sources', '', '--strict-mcp-config',
                    '--session-id' if not checkpoint['launched'] else '--resume', checkpoint['session_id']]
            if required_mcp:
                argv += ['--mcp-config', str(engine / 'mcp.json')]
            checkpoint['launched'] = True
            checkpoint['native_invocations'] += 1
            write_json(checkpoint_path, checkpoint)
            publish('running')
            last = None
            with (engine / 'claude.jsonl').open('a', encoding='utf-8') as log:
                process = subprocess.Popen(argv, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                checkpoint.update(native_pid=process.pid, native_identity=process_identity(process.pid))
                write_json(checkpoint_path, checkpoint)
                events = NativeEvents(process.stdout, log, artifacts, required_mcp=required_mcp)
                while True:
                    if stopped:
                        publish('failed', 'INTERRUPTED')
                        return 130
                    exited = process.poll() is not None
                    events.poll(final=exited)
                    if events.native_version:
                        old_version = checkpoint.get('native_version')
                        if old_version and old_version != events.native_version:
                            publish('failed', 'HARNESS_VERSION_CHANGED')
                            return 1
                        if not old_version:
                            checkpoint['native_version'] = events.native_version
                            write_json(checkpoint_path, checkpoint)
                            artifacts.event('harness.initialized', {'version': events.native_version,
                                'configured_max_output_tokens': env.get('CLAUDE_CODE_MAX_OUTPUT_TOKENS')})
                    artifacts.refresh()
                    try:
                        raw = native_path.read_bytes()
                        state = json.loads(raw)
                    except (FileNotFoundError, json.JSONDecodeError):
                        state, raw = {}, None
                    if (raw != last or exited) and time.time() < deadline:
                        observed_candidate=None
                        if state.get('candidate') is not None:
                            try:
                                candidate = checked_candidate(state['candidate'], work)
                            except (ValueError, KeyError, TypeError):
                                if stop_policy != 'fixed-deadline' or best is None:
                                    raise
                                artifacts.event('candidate.rejected', {'reason': 'INVALID_SUCCESSOR'})
                            else:
                                best = candidate
                                observed_candidate=candidate
                                publish('running')
                        if state:
                            artifacts.record_plan(checkpoint,state,observed_candidate)
                            write_json(checkpoint_path,checkpoint)
                        last = raw
                    if events.mcp_failed:
                        publish('failed', 'MCP_UNAVAILABLE')
                        return 1
                    if events.quota:
                        publish('budget_exhausted', 'PROVIDER_QUOTA_EXHAUSTED')
                        return 0
                    if events.failure:
                        rejection = events.output_token_rejection
                        current_cap = env.get('CLAUDE_CODE_MAX_OUTPUT_TOKENS')
                        if (rejection and not checkpoint.get('output_token_recovery') and
                                (current_cap is None or rejection['allowed'] < int(current_cap)) and
                                time.time() < deadline):
                            # Recover one concrete transport rejection within this same run.
                            # The original task, session, candidate and absolute deadline stay fixed.
                            recovery = {**rejection, 'http_status': 400, 'at': time.time(),
                                'session_id': checkpoint['session_id'],
                                'failed_native_invocation': checkpoint['native_invocations'],
                                'research_deadline_epoch': deadline}
                            checkpoint['output_token_recovery'] = recovery
                            write_json(checkpoint_path, checkpoint)
                            write_json(engine / 'output-token-recovery.json', recovery)
                            artifacts.event('model.output_limit_recovery', recovery)
                            stop_tree(process)
                            events.poll(final=True)
                            events.close()
                            events = None
                            process = None
                            env['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] = str(rejection['allowed'])
                            break
                        if events.failure == 'PROVIDER_TRANSPORT_INTERRUPTED':
                            write_json(engine / 'transport-interruption.json', {
                                'status': 'interrupted', 'at': time.time(),
                                'session_id': checkpoint['session_id'],
                                'native_invocations': checkpoint['native_invocations'],
                                'original_research_deadline_epoch': deadline,
                                'candidate_preserved': best is not None,
                                'resume_requires_existing_job_and_checkpoint_reconciliation': True})
                        publish('failed', events.failure)
                        return 75 if events.failure == 'PROVIDER_TRANSPORT_INTERRUPTED' else 1
                    if time.time() >= deadline:
                        research_window_complete = stop_policy == 'fixed-deadline' and best is not None
                        publish('completed' if stop_policy == 'fixed-deadline' and best is not None else 'failed',
                                None if stop_policy == 'fixed-deadline' and best is not None else 'DEADLINE_REACHED')
                        return 0 if stop_policy == 'fixed-deadline' and best is not None else 1
                    if exited:
                        healthy = process.returncode == 0 and events.mcp_ready and state.get('status') != 'failed'
                        if healthy and stop_policy == 'fixed-deadline':
                            artifacts.event('research.turn_completed', {'session_id': checkpoint['session_id'], 'native_invocations': checkpoint['native_invocations']})
                            events.close()
                            events = None
                            stop_tree(process)
                            process = None
                            break
                        if healthy and state.get('status') == 'completed' and best is not None:
                            publish('completed')
                            return 0
                        if healthy and state.get('status') == 'running' and best is not None:
                            if not checkpoint.get('handoff_recovery'):
                                checkpoint['handoff_recovery'] = {
                                    'at': time.time(), 'session_id': checkpoint['session_id'],
                                    'research_deadline_epoch': deadline,
                                    'after_native_invocation': checkpoint['native_invocations']}
                                write_json(checkpoint_path, checkpoint)
                                artifacts.event('handoff.recovery_started', checkpoint['handoff_recovery'])
                                events.close()
                                events = None
                                stop_tree(process)
                                process = None
                                prompt = HANDOFF_PROMPT
                                break
                            publish('failed', 'INCOMPLETE_HANDOFF')
                            return 1
                        if healthy and state.get('status') == 'completed' and best is None:
                            publish('failed', 'MISSING_CANDIDATE')
                            return 1
                        if process.returncode == 0 and events.mcp_ready and state.get('status') == 'failed':
                            publish('failed', 'AGENT_REPORTED_FAILED')
                            return 1
                        publish('failed', 'NATIVE_ENGINE_FAILED')
                        return 1
                    time.sleep(0.2)
    except Exception:
        publish('failed', 'RSI_BRIDGE_FAILED')  # Never serialize keys/backend exceptions.
        return 1
    finally:
        if process is not None:
            stop_tree(process)
            if 'events' in locals() and events is not None:
                with (engine / 'claude.jsonl').open('a', encoding='utf-8') as final_log:
                    events.log = final_log
                    events.poll(final=True)
                events.close()
        if artifacts:
            if artifacts.status == 'running':
                artifacts.refresh('interrupted', best)
            artifacts.event('engine.stopped', {'status':artifacts.status})
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


@contextmanager
def resource_service(workspace, registry, executable, completed_resume=False):
    """Start the deployment's resource service before exposing its MCP tool."""
    if registry is None or completed_resume:
        yield
        return
    from rsi_agent import tools
    workspace=Path(workspace).resolve();registry=Path(registry).resolve()
    end=tools.deadline(workspace)
    expected={'registry_path':str(registry),'deadline_epoch':tools.read(workspace/'control/BASELINE_SUPPORT.json')['deadline_epoch']}
    heartbeat=tools.read(workspace/'artifacts/resources/service.json')
    running=heartbeat.get('status')=='running' and time.time()-heartbeat.get('checked_epoch',0)<15
    if running:
        if tools.read(workspace/'control/RESOURCE_BINDING.json')!=expected:
            raise ValueError('Existing resource service belongs to another binding')
        yield
        return
    logs=workspace/'.engine';logs.mkdir(parents=True,exist_ok=True)
    with (logs/'resource-service.log').open('a') as log:
        process=subprocess.Popen([str(executable),'-m','rsi_ml.resources','--workspace',str(workspace),'--registry',str(registry)],stdout=log,stderr=log)
        try:
            until=min(end,time.time()+15)
            while time.time()<until:
                heartbeat=tools.read(workspace/'artifacts/resources/service.json')
                if heartbeat.get('status')=='running' and time.time()-heartbeat.get('checked_epoch',0)<15:
                    if tools.read(workspace/'control/RESOURCE_BINDING.json')!=expected:
                        raise ValueError('Resource service binding differs')
                    break
                if process.poll() is not None:raise RuntimeError('Resource service failed; inspect its task log')
                time.sleep(.1)
            else:raise TimeoutError('Resource service was not ready within the original task window')
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()
            tools.write(workspace/'artifacts/resources/service.json',{'status':'stopped','checked_epoch':time.time(),'capabilities':['resources']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-engine-config', type=Path, help='Write a local descriptor with absolute paths and exit')
    for name in ('task', 'result', 'workspace'):
        parser.add_argument('--' + name, type=Path, default=os.environ.get('KAGGLE_AUTO_' + name.upper()))
    parser.add_argument('--claude', default='claude', help='Claude Code executable (also used by offline tests)')
    parser.add_argument('--skills-config', type=Path, help='Framework-owned complete library configuration')
    parser.add_argument('--skills-fingerprint', help='Exact shared dependency identity fixed by generated configuration')
    parser.add_argument('--framework-fingerprint', help='Exact main Agent, experience view and adapter identity')
    parser.add_argument('--research-stop-policy', choices=('agent-decides', 'fixed-deadline'), default='agent-decides', help='Ordinary autonomous task or fixed-duration research comparison')
    parser.add_argument('--delivery-reserve-seconds', type=float, default=0, help='Time reserved from the original task deadline for delivery; required for fixed-deadline')
    parser.add_argument('--resource-registry', type=Path, help='Host-owned inventory for this deployment')
    parser.add_argument('--resource-service-python', type=Path, help='Explicit research-host interpreter for the resource service')
    args = parser.parse_args()
    if bool(args.resource_registry)!=bool(args.resource_service_python):
        parser.error('Supply resource registry and research-host interpreter together')
    try:
        execution_policy(args.research_stop_policy, args.delivery_reserve_seconds)
    except ValueError as error:
        parser.error(str(error))
    if args.write_engine_config:
        config_path = args.skills_config or (DEFAULT_SKILLS_CONFIG if DEFAULT_SKILLS_CONFIG.is_file() else None)
        config = load_skills_config(config_path)
        dependency = fingerprint(skills_catalog(source=config['library_path']))
        framework = framework_identity()
        command = [sys.executable, '-I', str(Path(__file__).resolve()), '--skills-fingerprint', dependency,
                   '--framework-fingerprint', framework, '--claude', args.claude,
                   '--research-stop-policy', args.research_stop_policy, '--delivery-reserve-seconds', str(args.delivery_reserve_seconds)]
        if config_path is not None:
            command += ['--skills-config', str(config_path.resolve())]
        if args.resource_registry is not None:
            command += ['--resource-registry',str(args.resource_registry.resolve()),'--resource-service-python',str(args.resource_service_python.absolute())]
        write_json(args.write_engine_config, {'name': 'rsi-agent', 'strategy_version': strategy_version(dependency, framework, args.research_stop_policy, args.delivery_reserve_seconds),
                   'command': command,
                   'protocols': ['anthropic-messages']})
        return 0
    if not all((args.task, args.result, args.workspace)):
        parser.error('Supply task, result and workspace paths')
    completed_resume=(os.environ.get('KAGGLE_AUTO_RESUME')=='1' and args.result.is_file() and read_json(args.result).get('status')=='completed')
    try:
        with resource_service(args.workspace,args.resource_registry,args.resource_service_python,completed_resume):
            return run(args.task, args.result, args.workspace, args.claude, args.skills_fingerprint, args.framework_fingerprint, args.skills_config, args.research_stop_policy, args.delivery_reserve_seconds)
    except (OSError,ValueError,RuntimeError,TimeoutError):
        write_json(args.result,{'engine_protocol_version':1,'status':'failed','error':{'code':'RESOURCE_SERVICE_UNAVAILABLE'}})
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
