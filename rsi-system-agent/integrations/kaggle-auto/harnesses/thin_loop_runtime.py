"""White-box, stdlib-only Python Agent Loop running inside the Host namespace.

Connects to the Host model gateway (`http://model.rsi`) via Responses or
Anthropic Messages protocol, exposes role-scoped local tools + stdio MCP tools,
executes pluggable LoopMiddlewares (compaction, anti-spin, budget guard, or
custom external middlewares), enforces structured final submission, and emits
standard stream-json events compatible with ds41_runtime.py.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
import urllib.error
import urllib.request

VERSION = 'thin-loop-0.1.0'
MAX_TOOL_OUTPUT_CHARS = 32000


def _bootstrap_package():
    """Allow running directly by script path even when rsi_agent is not pip-installed."""
    if 'rsi_agent.harnesses.middlewares.base' in sys.modules:
        return
    try:
        import rsi_agent.harnesses.middlewares.base  # noqa: F401
        return
    except ImportError:
        pass
    pkg_dir = Path(__file__).resolve().parents[1]
    harness_dir = Path(__file__).resolve().parent
    mw_dir = harness_dir / 'middlewares'
    for mod_name, path in (
        ('rsi_agent', pkg_dir),
        ('rsi_agent.harnesses', harness_dir),
        ('rsi_agent.harnesses.middlewares', mw_dir),
    ):
        if mod_name not in sys.modules:
            pkg = types.ModuleType(mod_name)
            pkg.__path__ = [str(path)]
            sys.modules[mod_name] = pkg


def _emit(event):
    sys.stdout.write(json.dumps(event, ensure_ascii=False) + '\n')
    sys.stdout.flush()


def _truncate(text, limit=MAX_TOOL_OUTPUT_CHARS):
    text = str(text)
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    omitted = len(text) - limit
    return f'{text[:head]}\n...[truncated {omitted} chars]...\n{text[-tail:]}'


def _save_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


class StdioMCPClient:
    """Minimal JSON-RPC 2.0 client over stdio for Host-bound MCP servers."""

    def __init__(self, name, cfg, workspace):
        self.name = name
        self.cfg = cfg
        self.workspace = Path(workspace)
        self.proc = None
        self._next_id = 1
        self.tools = []

    def start(self):
        env = dict(os.environ)
        if isinstance(self.cfg.get('env'), dict):
            env.update({str(k): str(v) for k, v in self.cfg['env'].items()})
        cmd = [self.cfg['command'], *(self.cfg.get('args') or [])]
        cwd = self.cfg.get('cwd') or str(self.workspace)
        self.proc = subprocess.Popen(
            cmd, cwd=cwd, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
        )
        self._rpc('initialize', {
            'protocolVersion': '2024-11-05',
            'capabilities': {},
            'clientInfo': {'name': 'rsi-thin-loop', 'version': VERSION},
        })
        listed = self._rpc('tools/list', {})
        self.tools = list((listed or {}).get('tools') or [])
        return self.tools

    def _rpc(self, method, params):
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError(f'MCP server {self.name} is not running')
        rid = self._next_id
        self._next_id += 1
        req = {'jsonrpc': '2.0', 'id': rid, 'method': method, 'params': params}
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + '\n')
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                stderr_tail = ''
                try:
                    stderr_tail = (self.proc.stderr.read() or '')[-400:]
                except Exception:
                    pass
                raise RuntimeError(f'MCP server {self.name} closed stdout: {stderr_tail}')
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get('id') != rid:
                continue
            if 'error' in msg and msg['error']:
                raise RuntimeError(f"MCP {self.name} error: {msg['error'].get('message', msg['error'])}")
            return msg.get('result')

    def call_tool(self, tool_name, arguments):
        result = self._rpc('tools/call', {'name': tool_name, 'arguments': arguments or {}})
        content = (result or {}).get('content') or []
        texts = [item.get('text', '') for item in content if isinstance(item, dict) and item.get('type') == 'text']
        raw = '\n'.join(texts) if texts else json.dumps(result, ensure_ascii=False)
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                if result.get('isError'):
                    parsed.setdefault('is_error', True)
                return parsed
        except ValueError:
            pass
        return {'text': _truncate(raw), 'is_error': bool((result or {}).get('isError'))}

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=2)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        self.proc = None


class LocalToolBox:
    """Role-scoped local file/shell tools plus strict structured output tool."""

    def __init__(self, workspace, allowed_csv, json_schema, output_path, deadline_epoch):
        self.workspace = Path(workspace).resolve()
        self.allowed = {part.strip().lower() for part in str(allowed_csv or 'Read,Edit,Bash').split(',') if part.strip()}
        self.json_schema = json_schema
        self.output_path = Path(output_path) if output_path else None
        self.deadline_epoch = deadline_epoch
        self.submitted_output = None

    def _resolve(self, raw_path):
        p = Path(raw_path)
        return p if p.is_absolute() else (self.workspace / p)

    def tool_specs(self):
        specs = []
        if 'read' in self.allowed:
            specs.append({
                'name': 'read_file',
                'description': 'Read text file contents (supports optional start_line and end_line, 1-indexed).',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'path': {'type': 'string'},
                        'start_line': {'type': 'integer'},
                        'end_line': {'type': 'integer'},
                    },
                    'required': ['path'],
                },
            })
        if 'edit' in self.allowed or 'write' in self.allowed:
            specs.append({
                'name': 'write_file',
                'description': 'Write full text content to a file inside the workspace (creates parent dirs).',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'path': {'type': 'string'},
                        'content': {'type': 'string'},
                    },
                    'required': ['path', 'content'],
                },
            })
            specs.append({
                'name': 'edit_file',
                'description': 'Replace an exact target substring with replacement text in a workspace file.',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'path': {'type': 'string'},
                        'target': {'type': 'string'},
                        'replacement': {'type': 'string'},
                    },
                    'required': ['path', 'target', 'replacement'],
                },
            })
        if 'bash' in self.allowed:
            specs.append({
                'name': 'bash',
                'description': 'Run a bash command in the workspace directory with bounded timeout.',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'command': {'type': 'string'},
                        'timeout_seconds': {'type': 'integer'},
                    },
                    'required': ['command'],
                },
            })
        specs.append({
            'name': 'submit_final_output',
            'description': 'Submit the final structured JSON object matching the required role schema and end the turn.',
            'parameters': self.json_schema or {'type': 'object'},
        })
        return specs

    def execute(self, name, args):
        args = args if isinstance(args, dict) else {}
        if name == 'read_file':
            if 'read' not in self.allowed:
                return {'is_error': True, 'error': 'Read tool not permitted for this role'}
            p = self._resolve(args['path'])
            if not p.is_file():
                return {'is_error': True, 'error': f'File not found: {p}'}
            lines = p.read_text(errors='replace').splitlines()
            start = max(1, int(args.get('start_line') or 1))
            end = int(args.get('end_line') or min(len(lines), start + 399))
            sliced = lines[start - 1:end]
            return {'path': str(p), 'total_lines': len(lines), 'start_line': start, 'end_line': start + len(sliced) - 1,
                    'content': _truncate('\n'.join(sliced))}
        if name == 'write_file':
            if 'edit' not in self.allowed and 'write' not in self.allowed:
                return {'is_error': True, 'error': 'Write tool not permitted for this role'}
            p = self._resolve(args['path'])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args['content']))
            return {'path': str(p), 'bytes_written': len(str(args['content']).encode('utf-8'))}
        if name == 'edit_file':
            if 'edit' not in self.allowed and 'write' not in self.allowed:
                return {'is_error': True, 'error': 'Edit tool not permitted for this role'}
            p = self._resolve(args['path'])
            if not p.is_file():
                return {'is_error': True, 'error': f'File not found: {p}'}
            text = p.read_text()
            target = str(args['target'])
            if target not in text:
                return {'is_error': True, 'error': 'Target string not found in file'}
            updated = text.replace(target, str(args['replacement']))
            p.write_text(updated)
            return {'path': str(p), 'replacements': text.count(target)}
        if name == 'bash':
            if 'bash' not in self.allowed:
                return {'is_error': True, 'error': 'Bash tool not permitted for this role'}
            rem = max(1.0, (self.deadline_epoch - time.time()) - 5.0) if self.deadline_epoch else 300.0
            timeout = min(rem, float(args.get('timeout_seconds') or 180))
            try:
                proc = subprocess.run(
                    ['/bin/bash', '-c', str(args['command'])],
                    cwd=str(self.workspace),
                    capture_output=True, text=True, timeout=max(1.0, timeout),
                )
                return {
                    'exit_code': proc.returncode,
                    'stdout': _truncate(proc.stdout),
                    'stderr': _truncate(proc.stderr),
                    'is_error': proc.returncode != 0,
                }
            except subprocess.TimeoutExpired as exc:
                return {'exit_code': 124, 'error': f'Command timed out after {timeout:.0f}s',
                        'stdout': _truncate(exc.stdout or ''), 'stderr': _truncate(exc.stderr or ''), 'is_error': True}
        if name == 'submit_final_output':
            err = _validate_basic_schema(args, self.json_schema)
            if err:
                return {'is_error': True, 'error': 'Schema validation failed: ' + err}
            self.submitted_output = args
            if self.output_path:
                _save_atomic(self.output_path, args)
            return {'accepted': True, 'output_path': str(self.output_path) if self.output_path else None}
        return {'is_error': True, 'error': 'Unknown local tool: ' + name}


def _validate_basic_schema(obj, schema):
    if not isinstance(obj, dict):
        return 'final output must be a JSON object'
    if not isinstance(schema, dict):
        return None
    missing = [k for k in (schema.get('required') or []) if k not in obj]
    if missing:
        return 'missing required fields: ' + ', '.join(missing)
    return None


def _parse_json_or_sse(raw_bytes):
    text = raw_bytes.decode('utf-8', errors='replace').strip()
    if not text:
        raise ValueError('Empty provider response body')
    try:
        return json.loads(text)
    except ValueError:
        pass
    # Parse SSE stream (Responses API or Anthropic Messages API)
    last_completed = None
    msg = {'model': None, 'content': [], 'usage': {}, 'stop_reason': None}
    for line in text.splitlines():
        if not line.startswith('data:'):
            continue
        payload = line[5:].strip()
        if not payload or payload == '[DONE]':
            continue
        try:
            ev = json.loads(payload)
        except ValueError:
            continue
        kind = ev.get('type')
        if kind in ('response.completed', 'response.incomplete', 'response.failed') and isinstance(ev.get('response'), dict):
            last_completed = ev['response']
        elif kind == 'message_start' and isinstance(ev.get('message'), dict):
            msg['model'] = ev['message'].get('model')
            msg['usage'].update(ev['message'].get('usage') or {})
        elif kind == 'content_block_start' and isinstance(ev.get('content_block'), dict):
            msg['content'].append(dict(ev['content_block']))
        elif kind == 'content_block_delta' and msg['content']:
            delta = ev.get('delta') or {}
            block = msg['content'][-1]
            if delta.get('type') == 'text_delta':
                block['text'] = block.get('text', '') + delta.get('text', '')
            elif delta.get('type') == 'input_json_delta':
                block['_partial_json'] = block.get('_partial_json', '') + delta.get('partial_json', '')
        elif kind == 'content_block_stop' and msg['content']:
            block = msg['content'][-1]
            if '_partial_json' in block:
                raw_json = block.pop('_partial_json')
                try:
                    block['input'] = json.loads(raw_json) if raw_json else {}
                except ValueError:
                    block['input'] = {}
        elif kind == 'message_delta':
            msg['stop_reason'] = (ev.get('delta') or {}).get('stop_reason')
            msg['usage'].update(ev.get('usage') or {})
    if last_completed is not None:
        return last_completed
    if msg['content'] or msg['stop_reason']:
        return msg
    raise ValueError('Unparseable provider response: ' + text[:240])


def _call_responses_api(base_url, api_key, model, system_prompt, messages, tools, max_output_tokens, timeout):
    items = []
    for m in messages:
        role = m['role']
        if role == 'user':
            items.append({'role': 'user', 'content': m['content']})
        elif role == 'assistant':
            for r_item in m.get('reasoning_items') or []:
                items.append(r_item)
            if m.get('content'):
                items.append({'role': 'assistant', 'content': m['content']})
            for tc in m.get('tool_calls') or []:
                items.append({
                    'type': 'function_call',
                    'call_id': tc['id'],
                    'name': tc['name'],
                    'arguments': json.dumps(tc['arguments'], ensure_ascii=False),
                })
        elif role == 'tool':
            items.append({
                'type': 'function_call_output',
                'call_id': m['tool_call_id'],
                'output': m['content'],
            })
    tool_defs = [
        {'type': 'function', 'name': t['name'], 'description': t.get('description', ''),
         'parameters': t.get('parameters', {'type': 'object'}), 'strict': False}
        for t in tools
    ]
    payload = {
        'model': model,
        'instructions': system_prompt,
        'input': items,
        'tools': tool_defs,
        'max_output_tokens': max_output_tokens,
        'stream': True,
    }
    req = urllib.request.Request(
        base_url.rstrip('/') + '/v1/responses',
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + api_key},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = _parse_json_or_sse(resp.read())
    text_parts = []
    tool_calls = []
    reasoning_items = []
    for item in data.get('output') or []:
        if not isinstance(item, dict):
            continue
        itype = item.get('type')
        if itype == 'reasoning':
            cleaned = {k: v for k, v in item.items() if k in ('type', 'id', 'summary', 'encrypted_content', 'content')}
            if cleaned.get('encrypted_content') or cleaned.get('summary'):
                reasoning_items.append(cleaned)
        elif itype == 'message':
            for block in item.get('content') or []:
                if isinstance(block, dict) and block.get('type') in ('output_text', 'text'):
                    text_parts.append(block.get('text', ''))
        elif itype == 'function_call':
            raw_args = item.get('arguments')
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except ValueError:
                    parsed_args = {}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                parsed_args = {}
            tool_calls.append({
                'id': item.get('call_id') or item.get('id') or f'call_{len(tool_calls)}',
                'name': item['name'],
                'arguments': parsed_args,
            })
    status = data.get('status')
    stop_reason = status
    if status == 'incomplete':
        stop_reason = ((data.get('incomplete_details') or {}).get('reason')) or 'output_length'
    return {
        'model': data.get('model') or model,
        'text': '\n'.join(p for p in text_parts if p),
        'tool_calls': tool_calls,
        'reasoning_items': reasoning_items,
        'usage': data.get('usage') or {},
        'stop_reason': stop_reason,
    }


def _call_messages_api(base_url, api_key, model, system_prompt, messages, tools, max_output_tokens, timeout):
    formatted = []
    for m in messages:
        role = m['role']
        if role == 'user':
            formatted.append({'role': 'user', 'content': m['content']})
        elif role == 'assistant':
            blocks = []
            if m.get('content'):
                blocks.append({'type': 'text', 'text': m['content']})
            for tc in m.get('tool_calls') or []:
                blocks.append({'type': 'tool_use', 'id': tc['id'], 'name': tc['name'], 'input': tc['arguments']})
            formatted.append({'role': 'assistant', 'content': blocks or [{'type': 'text', 'text': ''}]})
        elif role == 'tool':
            block = {'type': 'tool_result', 'tool_use_id': m['tool_call_id'], 'content': m['content']}
            if formatted and formatted[-1]['role'] == 'user' and isinstance(formatted[-1]['content'], list):
                formatted[-1]['content'].append(block)
            else:
                formatted.append({'role': 'user', 'content': [block]})
    tool_defs = [
        {'name': t['name'], 'description': t.get('description', ''),
         'input_schema': t.get('parameters', {'type': 'object'})}
        for t in tools
    ]
    payload = {
        'model': model,
        'system': system_prompt,
        'messages': formatted,
        'tools': tool_defs,
        'max_tokens': max_output_tokens,
        'stream': True,
    }
    req = urllib.request.Request(
        base_url.rstrip('/') + '/v1/messages',
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={
            'Content-Type': 'application/json',
            'x-api-key': api_key,
            'anthropic-version': '2023-06-01',
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = _parse_json_or_sse(resp.read())
    text_parts = []
    tool_calls = []
    for block in data.get('content') or []:
        if not isinstance(block, dict):
            continue
        if block.get('type') == 'text':
            text_parts.append(block.get('text', ''))
        elif block.get('type') == 'tool_use':
            tool_calls.append({
                'id': block.get('id') or f'call_{len(tool_calls)}',
                'name': block['name'],
                'arguments': block.get('input') if isinstance(block.get('input'), dict) else {},
            })
    return {
        'model': data.get('model') or model,
        'text': '\n'.join(p for p in text_parts if p),
        'tool_calls': tool_calls,
        'usage': data.get('usage') or {},
        'stop_reason': data.get('stop_reason'),
    }


def _is_retryable_http(code, body_text):
    if code in (502, 503, 504):
        return True
    if code == 429:
        low = (body_text or '').lower()
        non_retry = ('insufficient_quota', 'usage limit', 'quota exceeded', 'billing',
                     'budget_admission', 'owner_api_dollar_exhausted', '额度不足')
        return not any(w in low for w in non_retry)
    return False


def _invoke_model_with_retry(call_fn, deadline_epoch, max_retries=2):
    for attempt in range(max_retries + 1):
        timeout = max(5.0, min(120.0, (deadline_epoch - time.time()) if deadline_epoch else 120.0))
        try:
            return call_fn(timeout)
        except urllib.error.HTTPError as err:
            body = ''
            try:
                body = err.read(1024).decode('utf-8', errors='replace')
            except Exception:
                pass
            if attempt < max_retries and _is_retryable_http(err.code, body):
                backoff = min(3.0 * (attempt + 1), max(0.0, (deadline_epoch - time.time()) - 5.0) if deadline_epoch else 3.0)
                if backoff > 0.1:
                    time.sleep(backoff)
                    continue
            raise _ProviderHTTPError(err.code, err.reason, body)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
            if isinstance(err, ValueError) and 'Empty provider response body' not in str(err):
                raise
            if attempt < max_retries:
                backoff = min(2.0 * (attempt + 1), max(0.0, (deadline_epoch - time.time()) - 5.0) if deadline_epoch else 2.0)
                if backoff > 0.1:
                    time.sleep(backoff)
                    continue
            raise


class _ProviderHTTPError(Exception):
    def __init__(self, code, reason, body):
        super().__init__(f'unexpected status {code} {reason}: {body[:300]}')
        self.code = code
        self.reason = reason
        self.body = body


def _try_decode_json_object(text):
    text = (text or '').strip()
    if not text:
        return None
    lines = text.splitlines()
    if len(lines) > 2 and lines[0].lower() in ('```', '```json') and lines[-1] == '```':
        text = '\n'.join(lines[1:-1]).strip()
    try:
        val = json.loads(text)
        return val if isinstance(val, dict) else None
    except ValueError:
        return None


def run_loop(spec, prompt_text):
    _bootstrap_package()
    from rsi_agent.harnesses.middlewares.base import MiddlewareChain, load_middlewares

    workspace = Path(spec['workspace']).resolve()
    session_id = spec['session']
    session_file = workspace / '.agent-home' / 'sessions' / f'{session_id}.json'
    resume = bool(spec.get('resume'))
    deadline_epoch = spec.get('deadline_epoch')
    max_turns = spec.get('max_turns')
    protocol = spec.get('protocol', 'responses')
    base_url = os.environ.get('RSI_MODEL_BASE_URL', spec.get('base_url', 'http://model.rsi'))
    api_key = os.environ.get('RSI_THIN_LOOP_GATEWAY_KEY') or os.environ.get('RSI_DS41_PROVIDER_KEY') or 'task-local-gateway'

    toolbox = LocalToolBox(
        workspace=workspace,
        allowed_csv=spec.get('tools', 'Read,Edit,Bash'),
        json_schema=spec.get('json_schema'),
        output_path=spec.get('output_path'),
        deadline_epoch=deadline_epoch,
    )
    middlewares = MiddlewareChain(load_middlewares(spec.get('middlewares')))

    # Connect MCP servers declared in control/mcp.json
    mcp_clients = {}
    mcp_statuses = []
    mcp_tool_map = {}
    mcp_config_path = spec.get('mcp_config_path')
    required_servers = set(spec.get('required_servers') or [])
    try:
        if mcp_config_path and Path(mcp_config_path).is_file():
            mcp_cfg = json.loads(Path(mcp_config_path).read_text()).get('mcpServers') or {}
            for srv_name, srv_cfg in mcp_cfg.items():
                if 'command' not in srv_cfg:
                    mcp_statuses.append({'name': srv_name, 'status': 'unsupported_transport'})
                    continue
                client = StdioMCPClient(srv_name, srv_cfg, workspace)
                try:
                    srv_tools = client.start()
                    mcp_clients[srv_name] = client
                    mcp_statuses.append({'name': srv_name, 'status': 'connected', 'tool_count': len(srv_tools)})
                    for t in srv_tools:
                        exposed = f"mcp__{srv_name}__{t['name']}"
                        mcp_tool_map[exposed] = (client, t['name'], {
                            'name': exposed,
                            'description': t.get('description', ''),
                            'parameters': t.get('inputSchema', {'type': 'object'}),
                        })
                except Exception as error:
                    mcp_statuses.append({'name': srv_name, 'status': 'failed', 'error': str(error)[:240]})

        _emit({
            'type': 'system',
            'subtype': 'init',
            'claude_code_version': VERSION,
            'session_id': session_id,
            'mcp_servers': mcp_statuses,
        })
        connected = {s['name'] for s in mcp_statuses if s.get('status') == 'connected'}
        if required_servers - connected:
            _emit({
                'type': 'result',
                'is_error': True,
                'result': 'Required MCP servers unavailable: ' + ', '.join(sorted(required_servers - connected)),
            })
            return 1

        all_tools = toolbox.tool_specs() + [entry[2] for entry in mcp_tool_map.values()]
        system_prompt = (
            'You are an autonomous research agent running inside an isolated workspace. '
            'Use the provided tools carefully, verify every file and metric, and when ready '
            'call `submit_final_output` with the exact structured JSON required by your role.'
        )

        if resume and session_file.is_file():
            messages = json.loads(session_file.read_text())
            if prompt_text.strip():
                messages.append({'role': 'user', 'content': prompt_text})
        else:
            messages = [{'role': 'user', 'content': prompt_text}]

        loop_state = {
            'turn': 0,
            'max_turns': max_turns,
            'started_epoch': time.time(),
            'deadline_epoch': deadline_epoch,
            'last_input_tokens': 0,
            'compactions': 0,
            'spin_blocks': 0,
        }
        total_usage = {'input_tokens': 0, 'output_tokens': 0}

        while True:
            if deadline_epoch and time.time() >= deadline_epoch:
                _save_atomic(session_file, messages)
                _emit({'type': 'result', 'is_error': True, 'result': 'Original deadline reached'})
                return 1
            if max_turns is not None and loop_state['turn'] >= int(max_turns):
                _save_atomic(session_file, messages)
                _emit({'type': 'result', 'is_error': True, 'result': 'THIN_LOOP_MAX_TURNS'})
                return 1

            loop_state['turn'] += 1
            messages = middlewares.before_model(loop_state, messages)
            max_out = int(spec.get('max_output_tokens') or 8192)

            def _do_call(req_timeout):
                if protocol in ('messages', 'anthropic-messages'):
                    return _call_messages_api(
                        base_url, api_key, spec['model'], system_prompt, messages,
                        all_tools, max_out, req_timeout,
                    )
                return _call_responses_api(
                    base_url, api_key, spec['model'], system_prompt, messages,
                    all_tools, max_out, req_timeout,
                )

            try:
                reply = _invoke_model_with_retry(_do_call, deadline_epoch, max_retries=int(spec.get('transport_retries', 2)))
            except _ProviderHTTPError as err:
                _save_atomic(session_file, messages)
                _emit({
                    'type': 'result',
                    'is_error': True,
                    'api_error_status': err.code,
                    'result': str(err),
                })
                return 1
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
                _save_atomic(session_file, messages)
                _emit({'type': 'result', 'is_error': True, 'result': f'Transport error: {err}'})
                return 1

            usage = reply.get('usage') or {}
            in_tok = int(usage.get('input_tokens') or 0)
            out_tok = int(usage.get('output_tokens') or 0)
            loop_state['last_input_tokens'] = in_tok
            total_usage['input_tokens'] += in_tok
            total_usage['output_tokens'] += out_tok

            assistant_blocks = []
            if reply.get('text'):
                assistant_blocks.append({'type': 'text', 'text': reply['text']})
            for tc in reply.get('tool_calls') or []:
                assistant_blocks.append({'type': 'tool_use', 'id': tc['id'], 'name': tc['name'], 'input': tc['arguments']})
            _emit({'type': 'assistant', 'message': {'model': reply['model'], 'content': assistant_blocks}})

            assistant_msg = {
                'role': 'assistant',
                'content': reply.get('text') or '',
                'tool_calls': reply.get('tool_calls') or [],
            }
            if reply.get('reasoning_items'):
                assistant_msg['reasoning_items'] = reply['reasoning_items']
            messages.append(assistant_msg)

            if reply.get('stop_reason') in ('max_tokens', 'max_output_tokens', 'length') and not reply.get('tool_calls'):
                _save_atomic(session_file, messages)
                _emit({'type': 'result', 'is_error': True, 'result': 'Incomplete response returned, reason: max_output_tokens'})
                return 1

            if not reply.get('tool_calls'):
                # Accept plain JSON response if it satisfies the required schema directly.
                candidate = _try_decode_json_object(reply.get('text'))
                if candidate is not None and _validate_basic_schema(candidate, spec.get('json_schema')) is None:
                    if spec.get('output_path'):
                        _save_atomic(spec['output_path'], candidate)
                    _save_atomic(session_file, messages)
                    _emit({
                        'type': 'result',
                        'is_error': False,
                        'structured_output': candidate,
                        'usage': total_usage,
                        'middleware_stats': {
                            'compactions': loop_state['compactions'],
                            'spin_blocks': loop_state['spin_blocks'],
                            'turns': loop_state['turn'],
                        },
                    })
                    return 0
                messages.append({
                    'role': 'user',
                    'content': 'Call `submit_final_output` with the complete required JSON object, or continue using tools.',
                })
                continue

            for tc in reply['tool_calls']:
                tname = tc['name']
                targs = tc['arguments']
                allow, override = middlewares.before_tool(loop_state, tname, targs)
                if not allow:
                    tool_result = override if override is not None else {'is_error': True, 'error': 'blocked_by_middleware'}
                elif tname in mcp_tool_map:
                    client, orig_name, _ = mcp_tool_map[tname]
                    try:
                        tool_result = client.call_tool(orig_name, targs)
                    except Exception as err:
                        tool_result = {'is_error': True, 'error': str(err)}
                else:
                    tool_result = toolbox.execute(tname, targs)
                tool_result = middlewares.after_tool(loop_state, tname, targs, tool_result)
                messages.append({
                    'role': 'tool',
                    'tool_call_id': tc['id'],
                    'name': tname,
                    'content': _truncate(json.dumps(tool_result, ensure_ascii=False)),
                })

            _save_atomic(session_file, messages)
            if toolbox.submitted_output is not None:
                _emit({
                    'type': 'result',
                    'is_error': False,
                    'structured_output': toolbox.submitted_output,
                    'usage': total_usage,
                    'middleware_stats': {
                        'compactions': loop_state['compactions'],
                        'spin_blocks': loop_state['spin_blocks'],
                        'turns': loop_state['turn'],
                    },
                })
                return 0
    finally:
        for client in mcp_clients.values():
            client.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text())
    prompt_text = sys.stdin.read()
    return run_loop(spec, prompt_text)


if __name__ == '__main__':
    raise SystemExit(main())
