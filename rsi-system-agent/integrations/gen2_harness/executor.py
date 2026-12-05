"""Codex/Pi native sessions over the same physical sandbox."""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Callable, Protocol
from uuid import uuid4

from .gates import require
from .ledger import write_json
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
                 restart_stream=None):
        require(engine in {'codex', 'pi'}, 'unknown executor')
        self.engine, self.audit_root, self.tool_inventory = engine, audit_root.resolve(), tool_inventory
        self.session_id, self.receipt = None, None
        self.codex_input_total = 0
        self.pi_input_baseline = 0
        self.restart_stream = restart_stream

    def isolated_launch(self, role_spec: RoleSpec, sandbox_cfg: SandboxConfig) -> dict:
        require(self.receipt is None, 'a native adapter owns one session')
        started = time.monotonic()
        self.role = role_spec
        self.box = Sandbox(sandbox_cfg, protected=(self.audit_root,))
        self.resources = self._pi_resources()
        self.pi_tools = (*PI_TOOLS, *(name for path in self.role.extensions for name in EXTENSION_TOOLS.get(path, ())))
        require(bool(self.box.tools_socket) == (HOST_TOOLS_EXTENSION in self.role.extensions),
                'the Pi Host tools extension requires its dedicated socket')
        require(self.engine != 'codex' or self.box.gateway is None or self.tool_inventory is not None,
                'a Codex model relay must expose the actual tool list')
        self.isolation = self.box.selfcheck(timeout=min(role_spec.timeout, 30))
        if self.engine == 'pi':
            self.session_id = str(uuid4())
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
        return self._turn(role_spec.prompt, resume=False, timeout=max(0, role_spec.timeout - (time.monotonic() - started)))

    def resume(self, session_id: str, prompt: str, *, timeout: float | None = None) -> dict:
        require(bool(session_id) and session_id == self.session_id and self.receipt is not None,
                'resume requires the adapter’s own native session')
        return self._turn(prompt, resume=True, timeout=timeout)

    def bind_python_env(self, venv: Path) -> None:
        self.box.bind_python_env(venv)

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
        audit = self.audit_root / uuid4().hex
        audit.mkdir(mode=0o700, parents=True)
        (audit / 'prompt.txt').write_text(prompt)
        # Pi reads models.json from its session directory, whose settings are regenerated by Host on every turn.
        if self.engine == 'pi':
            config = self.box.home / 'state/pi/.agent-home/models.json'
            temp = self.box.home / 'policy/models.stage'
            temp.write_bytes((self.box.home / 'policy/models.json').read_bytes())
            temp.replace(config)
        argv, stdin = self._command(resume, prompt)
        limit = self.role.timeout if timeout is None else min(self.role.timeout, timeout)
        log = audit / 'transcript.jsonl'
        pending, restarted = b'', False

        def watch(chunk):
            nonlocal pending, restarted
            *lines, pending = (pending + chunk).split(b'\n')
            for raw in lines:
                if raw.startswith(b'{"type":"turn_end",'):
                    tokens = pi_input_tokens(json.loads(raw).get('message'))
                    self.pi_input_baseline = self.pi_input_baseline or tokens
                    if tokens and self.restart_stream(tokens, self.pi_input_baseline):
                        restarted = True
                        return True
            return False

        try:
            exit_code = self.box.run(argv, input=stdin, timeout=max(0, limit - (time.monotonic() - started)),
                                     transcript=log, stop_on_output=watch if self.restart_stream else None).returncode
        except subprocess.TimeoutExpired:
            exit_code = 124
        used = set()
        completed = native_failure = False
        research_complete = False
        pi_end = None
        input_tokens = 0
        with log.open(encoding='utf-8', errors='replace', newline='\n') as stream:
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
                        native_failure |= not isinstance(thread, str) or bool(self.session_id and thread != self.session_id)
                        self.session_id = self.session_id or thread
                    elif kind in {'turn.completed', 'turn.failed'}:
                        completed = kind == 'turn.completed'
                        usage = event.get('usage')
                        total = usage.get('input_tokens') if isinstance(usage, dict) else None
                        if type(total) is int and total >= self.codex_input_total:
                            # The native terminal event reports the thread total, including on resume.
                            input_tokens = total - self.codex_input_total
                            self.codex_input_total = total
                        break
                elif kind == 'message_end':
                    input_tokens = max(input_tokens, pi_input_tokens(event.get('message')))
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
        tools = {'mcp': [], 'web_search': False, 'used': sorted(used),
                 'effective': sorted(set(self.tool_inventory())) if self.tool_inventory else
                 (list(self.pi_tools) if self.engine == 'pi' else [])}
        write_json(audit / 'tools.json', tools)
        unexpected = any(name.startswith(('mcp__', 'multi_agent', 'web_search')) or 'funes' in name.lower()
                         for name in tools['effective'])
        inventory_ok = self.engine == 'pi' or self.box.gateway is None or bool(tools['effective'])
        status = 'ok' if exit_code == 0 and completed and self.session_id and inventory_ok and not native_failure and not unexpected else 'invalid'
        reason = None if status == 'ok' else ('timeout' if exit_code == 124 else 'native_exit' if exit_code else 'native_terminal')
        self.receipt = {'role': self.role.name, 'engine': self.engine, 'session_id': self.session_id,
                        'status': status, 'exit_code': exit_code, 'reason': 'cold_restart' if restarted else reason,
                        'research_complete': status == 'ok' and research_complete,
                        'seconds': time.monotonic() - started, 'input_tokens': input_tokens if input_tokens > 0 else None,
                        'transcript': str(log), 'tools': tools,
                        'isolation': self.isolation, 'resources': self.box.resource_policy}
        write_json(audit / 'EXECUTION.json', self.receipt)
        return self.receipt

    def collect_receipt(self) -> dict:
        require(self.receipt is not None, 'no execution receipt')
        return self.receipt
