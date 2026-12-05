"""Role, schema, and process adapter to the Research Host executable."""

import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from rsi_agent.bridge import process_identity, read_json, write_json
from rsi_agent.director_outcomes import TERMINAL
from rsi_agent.harnesses.base import TOOLS_BY_ROLE, load_harness
from rsi_agent.mcp_binding import prepare as prepare_mcp
from rsi_agent.plugins.plugin_api import PluginManager
from rsi_agent.plugins.transport_recovery import native_session

TOOLS = dict(TOOLS_BY_ROLE)


def host_cli_command(host_source, operation, *args, host_python=None):
    return [
        str(host_python or sys.executable),
        '-B',
        str(Path(host_source) / 'rsi-host'),
        operation,
        *args,
    ]


def terminate_host_tree(host_source, pid, host_python=None):
    if not host_source or not (Path(host_source) / 'rsi-host').is_file():
        return False
    subprocess.run(
        host_cli_command(host_source, 'terminate-tree', '--pid', str(pid), host_python=host_python),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return True


def run_native_turn(host_source, request, evidence, host_python=None):
    evidence_dir = Path(evidence)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    request_path = evidence_dir / 'NATIVE_REQUEST.json'
    write_json(request_path, request)
    process = subprocess.Popen(
        host_cli_command(host_source, 'native-turn', '--request', str(request_path), host_python=host_python),
    )
    try:
        return process.wait()
    except BaseException:
        if process.poll() is None:
            if not terminate_host_tree(host_source, process.pid, host_python=host_python):
                process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        raise


def base_output_schema(role):
    """Minimal core schema before ControllerPlugins register their extension fields."""
    string = {'type': 'string'}
    nullable_string = {'type': ['string', 'null']}
    nullable_int = {'type': ['integer', 'null']}
    nullable_number = {'type': ['number', 'null']}
    array = {'type': 'array', 'items': string}
    if role == 'director':
        task = {
            'type': 'object',
            'properties': {
                'id': string,
                'question': string,
                'hypothesis': string,
                'startpoint': string,
                'metrics': {
                    'type': 'object',
                    'properties': {
                        'primary': string,
                        'direction': string,
                        'threshold_reference': nullable_number,
                    },
                    'required': ['primary', 'direction', 'threshold_reference'],
                    'additionalProperties': False,
                },
                'rules': array,
                'budget': {
                    'type': 'object',
                    'properties': {
                        'seconds': {'type': 'integer'},
                        'gpu_seconds': {'type': 'integer'},
                        'api_usd_limit': nullable_number,
                        'model_requests': nullable_int,
                        'request_bytes': nullable_int,
                    },
                    'required': ['seconds', 'gpu_seconds', 'api_usd_limit', 'model_requests', 'request_bytes'],
                    'additionalProperties': False,
                },
                'return_conditions': array,
                'boundaries': array,
                'followup_candidate_id': nullable_string,
                'line_id': string,
            },
            'required': ['id', 'question', 'hypothesis', 'startpoint', 'metrics', 'rules',
                         'budget', 'return_conditions', 'boundaries', 'followup_candidate_id', 'line_id'],
            'additionalProperties': False,
        }
        direction = {
            'type': 'object',
            'properties': {
                'id': string,
                'hypothesis': string,
                'expected_gain': string,
                'estimated_cost': string,
                'evidence_refs': array,
            },
            'required': ['id', 'hypothesis', 'expected_gain', 'estimated_cost', 'evidence_refs'],
            'additionalProperties': False,
        }
        candidate = {
            'anyOf': [
                {'type': 'null'},
                {
                    'type': 'object',
                    'properties': {'task_id': string, 'path': string},
                    'required': ['task_id', 'path'],
                    'additionalProperties': False,
                },
            ]
        }
        notes_delta = {
            'anyOf': [
                {'type': 'null'},
                {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'kind': {'type': 'string', 'enum': ['searched', 'finding', 'hypothesis', 'regime_dead_end']},
                            'text': string,
                            'refs': array,
                        },
                        'required': ['kind', 'text', 'refs'],
                        'additionalProperties': False,
                    },
                },
            ]
        }
        research_requests = {
            'anyOf': [
                {'type': 'null'},
                {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'question': string,
                            'domains': array,
                            'year_from': nullable_int,
                            'seed_papers': array,
                        },
                        'required': ['question', 'domains', 'year_from', 'seed_papers'],
                        'additionalProperties': False,
                    },
                },
            ]
        }
        properties = {
            'id': string,
            'action': {'type': 'string', 'enum': ['dispatch', 'stop', 'wait', 'checkpoint', 'finish']},
            'based_on_revision': {'type': 'integer'},
            'reason': string,
            'evidence_refs': array,
            'tasks': {'type': 'array', 'items': task},
            'task_ids': array,
            'candidate': candidate,
            'directions': {'type': 'array', 'items': direction},
            'idle_rationale': nullable_string,
            'notes_delta': notes_delta,
            'research_requests': research_requests,
        }
        return {'type': 'object', 'properties': properties, 'required': list(properties.keys()), 'additionalProperties': False}
    properties = {
        'schema_version': {'type': 'integer', 'enum': [1]},
        'task_id': string,
        'action': {'type': 'string', 'enum': ['checkpoint', 'finish']},
        'status': {'type': 'string', 'enum': ['completed', 'refuted', 'failed', 'blocked', 'budget_exhausted']},
        'conclusion': string,
        'reason': string,
        'evidence_level': string,
        'evaluation': {
            'type': 'object',
            'properties': {
                'config': {
                    'type': 'object',
                    'properties': {'metric': string, 'mode': string, 'notes': string},
                    'required': ['metric', 'mode', 'notes'],
                    'additionalProperties': False,
                },
                'results': {
                    'type': 'object',
                    'properties': {'dev_score': nullable_number, 'summary': string},
                    'required': ['dev_score', 'summary'],
                    'additionalProperties': False,
                },
            },
            'required': ['config', 'results'],
            'additionalProperties': False,
        },
        'negative_findings': array,
        'artifacts': array,
        'raw_records': array,
        'route_reviews': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'claim': string,
                    'investigated': array,
                    'host_facts_relation': {'type': 'string', 'enum': ['consistent', 'conflict', 'not_checked']},
                    'remaining_unknowns': array,
                },
                'required': ['claim', 'investigated', 'host_facts_relation', 'remaining_unknowns'],
                'additionalProperties': False,
            },
        },
        'next_plan': nullable_string,
        'plan_outcome': {
            'anyOf': [
                {'type': 'null'},
                {
                    'type': 'object',
                    'properties': {'what_happened': string, 'evidence_refs': array, 'decision_changed': string},
                    'required': ['what_happened', 'evidence_refs', 'decision_changed'],
                    'additionalProperties': False,
                },
            ]
        },
        'candidate': {
            'anyOf': [
                {'type': 'null'},
                {
                    'type': 'object',
                    'properties': {'path': string, 'delivery_path': nullable_string},
                    'required': ['path', 'delivery_path'],
                    'additionalProperties': False,
                },
            ]
        },
        'env_facts': {'anyOf': [{'type': 'null'}, array]},
    }
    return {'type': 'object', 'properties': properties, 'required': list(properties.keys()), 'additionalProperties': False}


def output_schema(role, plugins=None):
    schema = base_output_schema(role)
    manager = plugins if isinstance(plugins, PluginManager) else PluginManager.from_config({'plugins': plugins})
    manager.dispatch_hook('extend_schema', role, schema)
    if role == 'director':
        ms = schema.get('properties', {}).get('mid_submit')
        if isinstance(ms, dict):
            for branch in ms.get('anyOf', []):
                if isinstance(branch, dict) and branch.get('type') == 'object' and isinstance(branch.get('properties'), dict):
                    branch['properties'].setdefault('development_candidate', {'type': ['string', 'null']})
                    req = branch.setdefault('required', [])
                    if 'development_candidate' not in req:
                        req.append('development_candidate')
    return schema


def cli_options(spec):
    executor = spec.get('native', {}).get('executor', 'claude')
    harness = load_harness(executor)
    schema = output_schema(spec['role'], plugins=spec.get('plugins'))
    return harness.build_cli_options(spec, schema)


def run(spec):
    if spec['backend'] == 'simulation':
        fixture = spec['fixture']
        time.sleep(fixture.get('delay_seconds', 0))
        if not fixture.get('omit_output'):
            write_json(spec['output'], fixture['output'])
        write_json(Path(spec['evidence']) / 'EXIT.json', {'exit_code': fixture.get('exit_code', 0), 'backend': 'simulation'})
        return fixture.get('exit_code', 0)
    executor = spec['native'].get('executor', 'claude')
    harness = load_harness(executor)
    clean_readonly_paths = [
        {k: v for k, v in item.items() if k != 'anchor'} if isinstance(item, dict) else item
        for item in spec['native'].get('readonly_paths', [])
    ]
    request = {
        'schema_version': 1,
        'workspace': spec['workspace'],
        'evidence': spec['evidence'],
        'prompt': spec['prompt'],
        'session': spec['session'],
        'resume': spec.get('resume', False),
        'deadline_epoch': spec['deadline_epoch'],
        'native': {**spec['native'], 'readonly_paths': clean_readonly_paths,
                   'cpu_slot': spec['native'].get('cpu_slot', spec.get('cpu_slot', 0))},
        'cli': cli_options(spec),
        'readonly': [*spec['readonly'], *clean_readonly_paths],
        'model_gateway': {'port': spec['gateway_port'], 'owner': spec['owner']},
        'expected_host_commit': spec.get('expected_host_commit'),
        'mcp': spec.get('mcp', {}),
        'services': spec.get('services', []),
        'resource_registry': spec.get('resource_registry'),
        'resource_references': spec.get('resource_references'),
    }
    for _k in ('web_search', 'offline', 'network_disabled', 'network'):
        if _k in spec and spec[_k] is not None:
            request[_k] = spec[_k]
    request = harness.adapt_request(spec, request)
    return run_native_turn(
        spec['native']['host_source'],
        request,
        spec['evidence'],
        host_python=spec['native'].get('host_python'),
    )


if __name__ == '__main__':
    def interrupted(*_):
        raise SystemExit(130)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    raise SystemExit(run(json.loads(Path(sys.argv[1]).read_text())))


def _host_python(config):
    return (config.get('native', {}).get('host_python')
            or config.get('mcp', {}).get('resource_service_python')
            or config.get('native', {}).get('python')
            or sys.executable)


def stop_owned(entry, process=None):
    pid = entry.get('pid')
    known_child = process is not None and process.pid == pid
    if not pid or (not known_child and process_identity(pid) != entry.get('process_identity')):
        return
    if entry.get('backend') == 'native' and terminate_host_tree(
        entry.get('host_source'), pid, host_python=entry.get('host_python')
    ):
        if process:
            process.wait(timeout=3)
        return
    # Each native helper is the leader of a new session, never a shared shell group.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        if sig == signal.SIGTERM:
            time.sleep(.1)


def _raw_model_cfg(controller, role, entry):
    plugin = controller.plugins.get('tier_routing')
    if plugin is not None and hasattr(plugin, 'resolve_raw_model_cfg'):
        return plugin.resolve_raw_model_cfg(controller, role, entry)
    if role == 'director':
        return controller.config.get('director_model') or controller.config['model']
    return controller.config['model']


def _effective_model_cfg(controller, model_cfg):
    if (isinstance(model_cfg, dict) and model_cfg.get('auth_mode') == 'chatgpt'
            and time.time() < controller.state.get('chatgpt_cooldown_until', 0)):
        fb = model_cfg.get('fallback_model')
        if isinstance(fb, dict) and fb.get('name'):
            return {**fb, 'auth_mode': fb.get('auth_mode') or 'gateway'}
    return model_cfg


def _resolve_model_cfg(controller, role, entry):
    plugin = controller.plugins.get('tier_routing')
    if plugin is not None:
        return plugin.resolve_model_cfg(controller, role, entry)
    return controller._effective_model_cfg(_raw_model_cfg(controller, role, entry))


def _record_subscription_usage(controller, owner, evidence_dir):
    ev = Path(evidence_dir)
    exit_path = ev / 'EXIT.json'
    if not exit_path.is_file():
        return
    try:
        receipt = read_json(exit_path)
    except (OSError, ValueError):
        return
    if receipt.get('auth_mode') != 'chatgpt' or not isinstance(receipt.get('usage'), dict):
        return
    recorded = controller.state.setdefault('subscription_usage_recorded', [])
    key = str(ev)
    if key in recorded:
        return
    raw_usage = receipt['usage']
    usage_to_record = raw_usage
    sess_id = receipt.get('session_id') or native_session(ev)
    sess_watermark = None
    if isinstance(sess_id, str) and sess_id:
        prev_by_sess = controller.state.setdefault('subscription_session_usage', {})
        prev = prev_by_sess.get(sess_id)
        usage_keys = (
            'input_tokens', 'output_tokens',
            'cached_input_tokens', 'cache_write_input_tokens', 'reasoning_output_tokens',
        )
        if (isinstance(prev, dict)
                and type(raw_usage.get('input_tokens')) is int
                and type(raw_usage.get('output_tokens')) is int
                and type(prev.get('input_tokens')) is int
                and type(prev.get('output_tokens')) is int
                and raw_usage['input_tokens'] >= prev['input_tokens']
                and raw_usage['output_tokens'] >= prev['output_tokens']):
            delta = {
                'input_tokens': raw_usage['input_tokens'] - prev['input_tokens'],
                'output_tokens': raw_usage['output_tokens'] - prev['output_tokens'],
            }
            for opt_key in ('cached_input_tokens', 'cache_write_input_tokens', 'reasoning_output_tokens'):
                if type(raw_usage.get(opt_key)) is int:
                    prev_v = prev.get(opt_key) if type(prev.get(opt_key)) is int else 0
                    delta[opt_key] = max(0, raw_usage[opt_key] - prev_v)
            usage_to_record = delta
        sess_watermark = {k: raw_usage[k] for k in usage_keys if type(raw_usage.get(k)) is int}
    model_name = controller.config['model']['name']
    spec_path = ev / 'SPEC.json'
    invocation = None
    if spec_path.is_file():
        try:
            usage_spec = read_json(spec_path)
            model_name = usage_spec.get('model') or model_name
            invocation = usage_spec.get('native_invocation')
        except (OSError, ValueError):
            pass
    ended = time.time()
    started = max(0.0, ended - float(receipt.get('seconds') or 0.0))
    if controller.budget.record_external_usage(owner, model_name, usage_to_record,
                                         upstream='codex_subscription',
                                         started_epoch=started, ended_epoch=ended,
                                         session_id=sess_id, native_invocation=invocation):
        recorded.append(key)
        if isinstance(sess_id, str) and sess_id and sess_watermark:
            controller.state.setdefault('subscription_session_usage', {})[sess_id] = sess_watermark


def _handle_subscription_quota(controller, role, entry):
    raw_cfg = _raw_model_cfg(controller, role, entry)
    cooldown = int(raw_cfg.get('cooldown_seconds', 1800)) if isinstance(raw_cfg, dict) else 1800
    until = time.time() + max(60, cooldown)
    controller.state['chatgpt_cooldown_until'] = max(controller.state.get('chatgpt_cooldown_until', 0), until)
    fb = raw_cfg.get('fallback_model') if isinstance(raw_cfg, dict) else None
    has_fallback = bool(isinstance(fb, dict) and fb.get('name'))
    controller.event('chatgpt.subscription_cooldown', {
        'role': role, 'owner': entry.get('owner'), 'cooldown_seconds': cooldown,
        'until_epoch': controller.state['chatgpt_cooldown_until'],
        'fallback_model': fb.get('name') if has_fallback else None,
    })
    controller.save()
    return has_fallback


def role_mcp_config(controller, owner, role, entry):
    config=copy.deepcopy(controller.config)
    mcp_cfg = config.get('mcp')
    if isinstance(mcp_cfg, dict) and mcp_cfg.get('tool_capabilities'):
        binding = mcp_cfg.setdefault('binding', {})
        if isinstance(binding, dict):
            binding.setdefault('research_store_dir', str(controller._research_store_dir()))
            binding.setdefault('paper_search_cache_dir', str(controller.root / 'control/paper-search-cache'))
            ctx_hint = controller._research_context_hint()
            if ctx_hint:
                binding.setdefault('research_context_hint', ctx_hint)
    total=config['budget'].get('gpu_seconds',0)
    if total:
        if role=='director':limit=0
        elif config['condition']=='I':limit=total//config['max_executors']
        else:limit=entry['task']['budget'].get('gpu_seconds',total if config['condition']=='S' else 0)
        config['mcp']['binding'].update(gpu_budget_path=str(controller.root/'control/GPU_BUDGET.json'),
            gpu_budget_owner='director' if role=='director' else owner,gpu_owner_seconds_budget=limit)
        if config['condition']=='I':
            binding=config['mcp']['binding']
            for group_key,owner_key in [('gpu_job_threads_budget','gpu_owner_threads_budget'),('gpu_job_memory_gib_budget','gpu_owner_memory_gib_budget')]:
                if group_key in binding:binding[owner_key]=binding[group_key]//config['max_executors']
    return config


def start(controller, owner, role, workspace, prompt, output, entry, fixture=None):
    invocation = entry.get('native_invocations', 0) + 1
    entry['native_invocations'] = invocation
    evidence = controller.root / 'native' / owner
    if invocation > 1:
        evidence = evidence / ('round-' + str(invocation))
    evidence.mkdir(parents=True, exist_ok=True)
    task_native = copy.deepcopy(controller.config.get('native', {}))
    base_readonly = [str(controller.root / 'inputs')]
    model_cfg = controller._resolve_model_cfg(role, entry)
    auth_mode = model_cfg.get('auth_mode') or controller.config.get('native', {}).get('codex_auth_mode') or 'gateway'
    spec = {'backend': controller.config['backend'], 'owner': owner, 'role': role, 'native_invocation': invocation,
            'workspace': str(workspace), 'output': str(output), 'evidence': str(evidence),
            'session': entry['session'],
            'model': model_cfg['name'],
            'auth_mode': auth_mode,
            'protocol': model_cfg.get('protocol') or controller.config.get('model', {}).get('protocol', 'responses'),
            'plugins': controller.config.get('plugins'),
            'resume': entry.get('resume', False),
            'cpu_slot': entry.get('cpu_slot', 0),
            'native': task_native, 'prompt': prompt,
            'gateway_port': controller.gateway_port, 'max_output_tokens': controller.config['budget']['max_output_tokens'],
            'deadline_epoch': entry['deadline_epoch'], 'readonly': base_readonly,
            'fixture': fixture}
    if model_cfg.get('reasoning_effort'):
        spec['reasoning_effort'] = model_cfg['reasoning_effort']
    if controller.config['backend'] == 'native' and not entry.get('delivery_only'):
        spec['expected_host_commit'] = read_json(controller.root / 'VERSIONS.json')['host_commit']
        connection = prepare_mcp(workspace, controller.role_mcp_config(owner,role,entry), entry['deadline_epoch'], controller.config['native']['host_source'])
        entry['deadline_epoch'] = connection.pop('effective_deadline_epoch', entry['deadline_epoch'])
        spec['deadline_epoch'] = entry['deadline_epoch']
        spec.update(connection)
    if role == 'executor' and controller.config['backend'] == 'native':
        host = Path(controller.config['native']['host_source'])
        # Expose helper paths reported by the Host snapshot, never hardcoded internal directories.
        snapshot = controller.root / 'implementation/HOST_IMPLEMENTATION.json'
        if snapshot.is_file():
            spec['readonly'] += [
                p for p in read_json(snapshot).get('readonly_helper_paths', []) if Path(p).exists()
            ]
        elif (host / 'rsi-host').exists():
            spec['readonly'].append(str(host / 'rsi-host'))
    if role == 'director' or controller.config['condition'] == 'D':
        spec['readonly'] += [e['workspace'] for e in controller.state['tasks'].values()
                             if e['status'] in TERMINAL and Path(e['workspace']).exists()]
    if role == 'director':
        spec['readonly'].append(str(controller.root / 'live'))
        spec['readonly'] += [e['evidence'] for e in controller.state['tasks'].values()
                             if e['status'] in TERMINAL and e.get('evidence') and Path(e['evidence']).exists()]
        if (controller.root / 'evaluations').exists():
            spec['readonly'].append(str(controller.root / 'evaluations'))
        if (controller.root / 'candidates').exists():
            spec['readonly'].append(str(controller.root / 'candidates'))
    else:
        if (controller.config['condition'] == 'D' or controller._is_competition()) and (controller.root / 'live/board').is_dir():
            spec['readonly'].append(str(controller.root / 'live/board'))
        if controller.config['condition'] == 'D' or controller._is_competition():
            r_dir = controller._research_store_dir()
            r_dir.mkdir(parents=True, exist_ok=True)
            spec['readonly'].append(str(r_dir))
            orient_p = controller._ensure_orientation_skeleton()
            spec['readonly'].append(str(orient_p.parent))
        mounted_ids = {entry.get('inherited_candidate_id'), entry.get('plan_followup_candidate_id')}
        for record in controller.state['candidates']:
            cand = (record.get('return') or {}).get('candidate')
            if not isinstance(cand, dict) or not cand.get('path'):
                continue
            if record['task_id'] == owner or (controller.config['condition'] == 'D' and record.get('id') in mounted_ids):
                parent = Path(cand['path']).parent
                if parent.exists() and not parent.is_relative_to(Path(workspace)):
                    spec['readonly'].append(str(parent))
        spec['readonly'] = list(dict.fromkeys(spec['readonly']))
    controller.plugins.dispatch_hook('on_start_turn', controller, owner, role, workspace, entry, spec)
    active_auth = spec.get('auth_mode') or 'gateway'
    if entry.get('resume') and entry.get('last_auth_mode') and entry['last_auth_mode'] != active_auth:
        spec['resume'] = False
        spec['session'] = str(uuid.uuid4())
        entry['session'] = spec['session']
        entry['resume'] = False
    entry['last_auth_mode'] = active_auth
    if active_auth == 'gateway':
        eff = controller._resolve_model_cfg(role, entry)
        if isinstance(eff, dict) and eff.get('name'):
            controller.budget.owner_models[owner] = eff
    if controller._is_competition():
        controller._install_native_skills(workspace)
    spec['readonly'] = list(dict.fromkeys(spec['readonly']))
    write_json(evidence / 'SPEC.json', spec)
    controller.budget.owner_phases[owner] = entry.get('phase', 'research')
    controller.budget.owner_deadlines[owner]=entry['deadline_epoch']
    controller.budget.owner_workspaces[owner]=str(workspace)
    controller.budget.owner_invocations[owner]=invocation
    command = [sys.executable, '-m', 'rsi_agent.director_native', str(evidence / 'SPEC.json')]
    with (evidence / 'helper.log').open('a') as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
    entry.update(pid=process.pid, process_identity=process_identity(process.pid), status='running',
                 owner=owner, output=str(output), evidence=str(evidence), backend=controller.config['backend'],
                 host_source=controller.config.get('native', {}).get('host_source'),
                 host_python=_host_python(controller.config))
    entry.setdefault('first_started_epoch', time.time())
    controller.processes[owner] = process
    controller.save()
