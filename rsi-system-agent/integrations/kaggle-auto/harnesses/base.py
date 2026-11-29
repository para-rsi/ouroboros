"""Pluggable HarnessPlugin protocol and registry for RSI native turns."""
import importlib
import inspect
import json
from pathlib import Path

from rsi_agent.bridge import read_json, transport_interrupted

TOOLS_BY_ROLE = {'director': 'Read,Bash', 'executor': 'Read,Edit,Bash'}


def classify_subscription_quota(error):
    """Detect ChatGPT/Codex subscription usage-limit or 429 quota exhaustion."""
    if not error:
        return False
    if isinstance(error, dict) and str(error.get('status')) == '429':
        return True
    message = error.get('message') if isinstance(error, dict) else error
    msg_low = str(message or '').lower()
    if not msg_low:
        return False
    return any(marker in msg_low for marker in (
        'usage limit', 'usage_limit', 'rate limit', 'rate_limit',
        'too many requests', '429', 'quota exceeded', 'insufficient_quota',
        'limit reached', 'weekly limit', 'hit your limit', 'try again in',
        'out of usage',
    ))


def classify_transient_error(error):
    """Shared transient transport / output-length classifier across harnesses."""
    if not error:
        return None
    if isinstance(error, dict) and str(error.get('status')) in ('401', '403', '429'):
        return None
    if transport_interrupted(json.dumps(error)):
        return 'provider_transport'
    message = error.get('message') if isinstance(error, dict) else error
    msg_low = str(message or '').lower()
    if message and (
            'unexpected status 502 bad gateway' in msg_low
            or 'unexpected status 503' in msg_low
            or 'unexpected status 504' in msg_low
            or 'workspace routing discovery failed' in msg_low
            or 'transport channel closed' in msg_low
            or 'falling back from websockets' in msg_low
            or 'error sending request' in msg_low
            or 'connection closed before' in msg_low
            or 'dns error' in msg_low
            or ('429 too many requests' in msg_low and not any(
                w in msg_low for w in ('insufficient_quota', 'usage limit', '额度不足', 'quota exceeded', 'billing')))):
        return 'provider_transport'
    if message and message.strip() in (
            'Incomplete response returned, reason: length',
            'Incomplete response returned, reason: max_output_tokens',
            'output_length',
            'max_tokens'):
        return 'output_length'
    return None


def read_tail_events(evidence_dir, max_bytes=65536):
    events_path = Path(evidence_dir) / 'events.jsonl'
    if not events_path.exists():
        return []
    out = []
    with events_path.open('rb') as stream:
        stream.seek(max(0, events_path.stat().st_size - max_bytes))
        for line in stream.read().decode(errors='replace').splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                out.append(event)
    return out


class HarnessPlugin:
    """Protocol implemented by every native turn execution harness."""

    name = ''

    def required_native_keys(self, native_cfg):
        return ('host_source', 'python')

    def validate_native_config(self, native_cfg, config):
        for key in self.required_native_keys(native_cfg):
            raw = native_cfg.get(key)
            if not raw or not Path(raw).exists():
                raise ValueError('Native path does not exist: ' + key)

    def build_cli_options(self, spec, schema):
        role = spec['role']
        opts = {
            'model': spec['model'],
            'tools': TOOLS_BY_ROLE[role],
            'allowed_tools': TOOLS_BY_ROLE[role],
            'disallowed_tools': 'Agent,Task,TeamCreate,TeamDelete,SendMessage',
            'max_turns': spec.get('native', {}).get('max_turns'),
            'max_output_tokens': spec['max_output_tokens'],
            'json_schema': schema,
            'output_path': spec['output'],
        }
        if spec.get('auth_mode'):
            opts['auth_mode'] = spec['auth_mode']
        if spec.get('reasoning_effort'):
            opts['reasoning_effort'] = spec['reasoning_effort']
        if spec.get('model_context_window'):
            opts['model_context_window'] = int(spec['model_context_window'])
        if spec.get('model_auto_compact_token_limit'):
            opts['model_auto_compact_token_limit'] = int(spec['model_auto_compact_token_limit'])
        return opts

    def adapt_request(self, spec, request):
        return request

    def classify_interruption(self, evidence_dir):
        evidence_dir = Path(evidence_dir)
        exit_path = evidence_dir / 'EXIT.json'
        receipt = read_json(exit_path) if exit_path.exists() else {}
        if receipt.get('exit_code') == 0:
            return None
        return classify_transient_error(receipt.get('native_error'))

    def source_file(self):
        try:
            path = inspect.getsourcefile(type(self))
            return Path(path).resolve() if path else None
        except TypeError:
            return None


def _builtin_harnesses():
    from rsi_agent.harnesses.claude import ClaudeHarness
    from rsi_agent.harnesses.codex import CodexHarness
    from rsi_agent.harnesses.thin_loop import ThinLoopHarness
    return {
        'claude': ClaudeHarness,
        'codex': CodexHarness,
        'thin_loop': ThinLoopHarness,
    }


def _import_harness_symbol(spec):
    if ':' not in spec:
        raise ValueError('Native executor must be claude, codex, thin_loop, or "module:Class": ' + str(spec))
    mod_name, attr_name = spec.split(':', 1)
    module = importlib.import_module(mod_name)
    obj = getattr(module, attr_name)
    if inspect.isclass(obj) or callable(obj):
        return obj
    raise ValueError('Harness target is not callable: ' + str(spec))


def load_harness(name_or_spec):
    name = name_or_spec or 'claude'
    builtins = _builtin_harnesses()
    factory = builtins.get(name)
    if factory is not None:
        return factory()
    return _import_harness_symbol(name)()
