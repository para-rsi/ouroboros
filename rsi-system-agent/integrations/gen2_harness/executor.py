"""Codex/Pi native sessions over the same physical sandbox."""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Callable, Protocol
from uuid import uuid4

from .budget import BudgetExpired
from .gates import require
from .ledger import write_json
from .model_relay import disabled_tool
from .presets import EXTENSION_TOOLS, HOST_TOOLS_EXTENSION, PI_COMMAND
from .sandbox import GATEWAY_URL, Sandbox, SandboxConfig

PI_TOOLS = ('read', 'bash', 'edit', 'write', 'grep', 'find', 'ls')
PI_APIS = ('anthropic-messages', 'openai-responses', 'openai-completions')
CODEX_COMMAND = ('/codex-bin',)
PI_COMPLETE = 'RESEARCH_COMPLETE'


def pi_input_tokens(message):
    usage = message.get('usage') if isinstance(message, dict) and message.get('role') == 'assistant' else None
    if isinstance(usage, dict):
        counts = [usage.get(key, 0) for key in ('input', 'cacheRead', 'cacheWrite')]
        if all(type(count) is int and count >= 0 for count in counts):
            return sum(counts)
    return 0


@dataclass(frozen=True)
class RoleSpec:
    name: str
    prompt: str
    command: tuple[str, ...]  # Inside the namespace, e.g. /runtime/bin/codex or node + cli.js.
    model: str
    timeout: float
    extensions: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    pi_api: str = 'anthropic-messages'

    def __post_init__(self):
        require(self.pi_api in PI_APIS, 'unknown Pi API')


class Executor(Protocol):
    def isolated_launch(self, role_spec: RoleSpec, sandbox_cfg: SandboxConfig) -> dict: ...
    def resume(self, session_id: str, prompt: str, *, timeout: float | None = None) -> dict: ...
    def collect_receipt(self) -> dict: ...
    def bind_python_env(self, venv: Path) -> None: ...


class NativeExecutor:
    def __init__(self, engine: str, audit_root: Path, *, tool_inventory: Callable[[], list[str]] | None = None,
                 restart_stream=None, interrupt=None):
        require(engine in {'codex', 'pi'}, 'unknown executor')
        self.engine, self.audit_root, self.tool_inventory = engine, audit_root.resolve(), tool_inventory
        self.session_id, self.receipt = None, None
        self.codex_input_total = 0
        self.pi_input_baseline = 0
        self.restart_stream, self.interrupt = restart_stream, interrupt
        self.isolation, self.pi_tools = None, ()

    def begin_execution(self, execution_id, prompt, role=None):
        if self.engine == 'pi' and self.session_id is None:
            self.session_id = str(uuid4())
        self.audit = self.audit_root / execution_id
        self.audit.mkdir(mode=0o700, parents=True)
        self.started = time.monotonic()
        self.restarted = False
        log = self.audit / 'transcript.jsonl'
        log.touch()
        (self.audit / 'prompt.txt').write_text(prompt)
        self.receipt = dict(execution_id=execution_id, role=role or self.role.name, engine=self.engine,
                            session_id=self.session_id, status='running', exit_code=None,
                            started_at=time.time(), transcript=str(log))
        write_json(self.audit / 'EXECUTION.json', self.receipt)

    def _begin_if_needed(self, prompt, role=None):
        if self.receipt is None or self.receipt['status'] != 'running':
            self.begin_execution(uuid4().hex, prompt, role)

    def isolated_launch(self, role_spec: RoleSpec, sandbox_cfg: SandboxConfig) -> dict:
        require(not hasattr(self, 'box'), 'a native adapter owns one session')
        self.role = role_spec
        self._begin_if_needed(role_spec.prompt, role_spec.name)
        try:
            return self._launch(sandbox_cfg)
        except (BudgetExpired, subprocess.TimeoutExpired):
            return self.recover_receipt('timeout', exit_code=124)

    def _launch(self, sandbox_cfg):
        self._configure(sandbox_cfg)
        return self._turn(self.role.prompt, resume=False, timeout=max(0, self.role.timeout - (time.monotonic() - self.started)))

    def restore(self, session_id, role, sandbox_cfg):
        require(not hasattr(self, 'box') and bool(session_id), 'restore requires a persisted native session')
        self.session_id, self.role = session_id, role
        self._configure(sandbox_cfg, reuse_state=True)
        self.receipt = {'status': 'restored'}
        return self

    def _configure(self, sandbox_cfg, *, reuse_state=False):
        role_spec = self.role
        self.box = Sandbox(sandbox_cfg, protected=(self.audit_root,), reuse_state=reuse_state)
        self.resources = self._pi_resources()
        self.pi_tools = (*PI_TOOLS, *(name for path in self.role.extensions for name in EXTENSION_TOOLS.get(path, ())),
                         *(self.box.ops_tools if self.box.tools_socket else ()))
        require(bool(self.box.tools_socket) == (HOST_TOOLS_EXTENSION in self.role.extensions),
                'the Pi Host tools extension requires its dedicated socket')
        require(self.engine != 'codex' or self.box.gateway is None or self.tool_inventory is not None,
                'a Codex model relay must expose the actual tool list')
        self.isolation = None if reuse_state else self.box.selfcheck(timeout=min(role_spec.timeout, 30))
        if self.engine == 'pi':
            api = role_spec.pi_api
            model = {'id': role_spec.model, 'name': role_spec.model, 'input': ['text']}
            base_url = GATEWAY_URL
            if api != 'anthropic-messages':
                base_url += '/v1'
                model.update(api=api, reasoning=True, contextWindow=200000, maxTokens=16384,
                             cost=dict(input=0, output=0, cacheRead=0, cacheWrite=0),
                             compat={'supportsMaxOutputTokens': True})
            write_json(self.box.home / 'policy/models.json', {'providers': {'gen2': {
                'baseUrl': base_url, 'api': api, 'apiKey': 'local-relay', 'models': [model]}}})

    def resume(self, session_id: str, prompt: str, *, timeout: float | None = None) -> dict:
        require(bool(session_id) and session_id == self.session_id and self.receipt is not None,
                'resume requires the adapter’s own native session')
        self._begin_if_needed(prompt)
        try:
            return self._turn(prompt, resume=True, timeout=timeout)
        except (BudgetExpired, subprocess.TimeoutExpired):
            return self.recover_receipt('timeout', exit_code=124)

    def bind_python_env(self, venv: Path) -> None:
        old = self.box.mounts.get('python-env')
        self.box.bind_python_env(venv)
        if self.box.mounts.get('python-env') != old:
            self.isolation = None

    def bind_gpu(self, index) -> None:
        self.box.bind_gpu(index)
        self.isolation = None

    def _pi_resources(self):
        if self.engine != 'pi':
            require(not (self.role.extensions or self.role.skills), 'explicit Pi resources require Pi')
            return []
        flags, names = [], set()
        for extension in self.role.extensions:
            self.box.readonly_file(extension)
            require(Path(extension).suffix in {'.js', '.mjs', '.ts'}, 'Pi extension must name a module')
            flags.extend(('-e', extension))
        for skill in self.role.skills:
            header, closing, _ = self.box.readonly_file(skill).read_text().partition('\n---\n')
            declared = re.findall(r'''^name:[ \t]*['"]?([a-z0-9-]+)['"]?[ \t]*$''', header, re.M)
            require(Path(skill).name == 'SKILL.md' and header.startswith('---\n') and closing and
                    len(declared) == 1 and declared[0] not in names,
                    'Pi skills require distinct atomic SKILL.md names')
            names.add(declared[0])
            flags.extend(('--skill', skill))
        return flags

    def _command(self, resume: bool, prompt: str) -> tuple[list[str], bytes]:
        if self.engine == 'pi':
            argv = [*self.role.command, '--mode', 'json', '--print', '--provider', 'gen2', '--model', self.role.model,
                    '--no-extensions', '--no-mcp', '--no-skills', '--no-prompt-templates', '--no-themes', '--no-context-files',
                    '--tools', ','.join(self.pi_tools), '--session-id', self.session_id, '--session-dir', '/state/pi/sessions']
            return [*argv, *self.resources, '--', prompt], b''
        provider = f'{{name="Gen2 relay",base_url="{GATEWAY_URL}/v1",wire_api="responses"}}'
        argv = [*self.role.command, 'exec', *(['resume'] if resume else []), '--json', '--skip-git-repo-check',
                '--ignore-user-config', '--ignore-rules', '--dangerously-bypass-approvals-and-sandbox',
                '--disable', 'memories', '--disable', 'plugins', '--disable', 'external_agent_memory_import',
                '--disable', 'multi_agent', '--disable', 'multi_agent_v2', '-c', 'web_search="disabled"', '-c', 'mcp_servers={}',
                '-c', 'model_provider="gen2"', '-c', f'model_providers.gen2={provider}', '-m', self.role.model]
        return [*argv, *([self.session_id] if resume else []), '-'], prompt.encode()

    def _turn(self, prompt: str, *, resume: bool, timeout=None) -> dict:
        started = time.monotonic()
        limit = self.role.timeout if timeout is None else timeout
        if self.isolation is None:
            self.isolation = self.box.selfcheck(timeout=min(limit, 30), fresh_homes=False)
        runtime = self.box.prepare_runtime(limit)
        if self.box.runtime_contract:
            env = runtime[1]
            gpu = (f"GPU {env['gpu_index']} {env['gpu_model'] or ''} ({env['gpu_total_mib']} MiB)"
                   if env['gpu_index'] is not None else 'CPU only')
            memory = env.get('memory_max_bytes', env.get('address_space_bytes_per_process'))
            memory_kind = 'process tree' if 'memory_max_bytes' in env else 'per-process address space'
            prompt += (f"\n\nRuntime from /policy/RUNTIME_ENV.json: {gpu}, {env['cpu_cores']} CPU cores, "
                       f"{memory // 1024**3} GiB {memory_kind}, {env['shm_gib']} GiB shared memory, "
                       f"{env['root_tmpfs_gib']} GiB root tmpfs, cache at {env['scratch']}. {env['contract']}")
            (self.audit / 'prompt.txt').write_text(prompt)
        # Pi reads models.json from its session directory, whose settings are regenerated by Host on every turn.
        if self.engine == 'pi':
            config = self.box.home / 'state/pi/.agent-home/models.json'
            temp = self.box.home / 'policy/models.stage'
            temp.write_bytes((self.box.home / 'policy/models.json').read_bytes())
            temp.replace(config)
        argv, stdin = self._command(resume, prompt)
        log = Path(self.receipt['transcript'])
        pending = b''

        def watch(chunk):
            nonlocal pending
            *lines, pending = (pending + chunk).split(b'\n')
            for raw in lines:
                if raw.startswith(b'{"type":"turn_end",'):
                    tokens = pi_input_tokens(json.loads(raw).get('message'))
                    self.pi_input_baseline = self.pi_input_baseline or tokens
                    if tokens and self.restart_stream(tokens, self.pi_input_baseline):
                        self.restarted = True
                        return True
            return False

        exit_code = self.box.run(argv, input=stdin, timeout=max(0, limit - (time.monotonic() - started)),
                                 transcript=log, stop_on_output=watch if self.restart_stream else None,
                                 runtime=runtime, interrupt=self.interrupt).returncode
        return self._finish(exit_code)

    def recover_receipt(self, reason, *, exit_code=None):
        if self.receipt['status'] == 'running':
            return self._finish(exit_code, reason=reason)
        self.receipt.update(status='invalid', reason=reason, research_complete=False)
        if exit_code is not None:
            self.receipt['exit_code'] = exit_code
        write_json(self.audit / 'EXECUTION.json', self.receipt)
        return self.receipt

    def _finish(self, exit_code, *, reason=None):
        used = set()
        completed = native_failure = False
        research_complete = False
        pi_end = None
        input_tokens = 0
        latest = {}
        with Path(self.receipt['transcript']).open(encoding='utf-8', errors='replace', newline='\n') as stream:
            for line in stream:
                if not line.endswith('\n'):
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get('type')
                if self.engine == 'codex':
                    if kind == 'thread.started':
                        thread = event.get('thread_id')
                        if isinstance(thread, str) and thread and self.session_id in (None, thread):
                            self.session_id = thread
                        else:
                            native_failure = True
                    elif kind == 'item.completed' and isinstance(event.get('usage'), dict):
                        latest = event['usage']
                    elif kind in {'turn.completed', 'turn.failed'}:
                        completed = kind == 'turn.completed'
                        usage = event.get('usage')
                        if isinstance(usage, dict):
                            latest = usage
                        total = usage.get('input_tokens') if isinstance(usage, dict) else None
                        if type(total) is int and total >= self.codex_input_total:
                            # The native terminal event reports the thread total, including on resume.
                            input_tokens = total - self.codex_input_total
                            self.codex_input_total = total
                        break
                elif kind in {'message_end', 'turn_end'}:
                    message = event.get('message')
                    tokens = pi_input_tokens(message)
                    if tokens or (isinstance(message, dict) and isinstance(message.get('usage'), dict)
                                  and message['usage'].get('output')):
                        input_tokens = tokens
                        latest = message['usage']
                elif kind == 'agent_end' and pi_end is None and event.get('willRetry') is False:
                    messages = event.get('messages')
                    assistants = [message for message in messages if isinstance(message, dict)
                                  and message.get('role') == 'assistant'] if isinstance(messages, list) else []
                    if assistants and isinstance(assistants[-1].get('stopReason'), str):
                        pi_end = assistants[-1]['stopReason'] == 'stop'
                        research_complete = any(part.get('text', '').strip().endswith(PI_COMPLETE) for part in
                                                assistants[-1].get('content', []) if part.get('type') == 'text')
                elif kind == 'agent_settled' and isinstance(event.get('aborted'), bool):
                    completed = pi_end is True and not event['aborted']
                    break
                if kind == 'tool_execution_start' and isinstance(event.get('toolName'), str):
                    used.add(event['toolName'])
                item = event.get('item', {})
                if isinstance(item, dict) and kind in {'item.started', 'item.completed'} and item.get('type') in {'command_execution', 'mcp_tool_call', 'file_change'}:
                    used.add(item.get('tool') or item['type'])
        try:
            effective = sorted(set(self.tool_inventory())) if self.tool_inventory else list(self.pi_tools)
        except (OSError, ValueError, TypeError):
            effective, reason = [], reason or 'tool_inventory'
        tools = dict(mcp=[], web_search=False, used=sorted(used), effective=effective)
        write_json(self.audit / 'tools.json', tools)
        unexpected = any(map(disabled_tool, tools['effective']))
        box = getattr(self, 'box', None)
        inventory_ok = self.engine == 'pi' or not getattr(box, 'gateway', None) or bool(effective)
        status = 'ok' if (reason is None and exit_code == 0 and completed and self.session_id and inventory_ok
                          and not native_failure and not unexpected) else 'invalid'
        if status != 'ok' and not reason:
            reason = 'timeout' if exit_code == 124 else 'native_exit' if exit_code else 'native_terminal'
        self.receipt = {**self.receipt, 'session_id': self.session_id,
                        'status': status, 'exit_code': exit_code, 'reason': 'cold_restart' if self.restarted else reason,
                        'research_complete': status == 'ok' and research_complete,
                        'finished_at': time.time(), 'seconds': time.monotonic() - self.started,
                        'input_tokens': input_tokens or latest.get('input_tokens'), 'latest_usage': latest,
                        'tools': tools, 'isolation': self.isolation, 'resources': getattr(box, 'resource_policy', None),
                        'gpu_index': box.gpu.index if box else None}
        write_json(self.audit / 'EXECUTION.json', self.receipt)
        return self.receipt

    def collect_receipt(self) -> dict:
        require(self.receipt is not None, 'no execution receipt')
        return self.receipt
