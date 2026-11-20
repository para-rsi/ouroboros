"""Materialize existing common MCP configuration for one isolated workspace.

Services themselves remain the existing research service and Research Host.
Their processes and namespace are owned by the Host native execution API.
"""
from pathlib import Path
import re
import shutil

from rsi_agent.bridge import read_json, write_json, write_mcp_config
from rsi_agent.tools import PUBLIC_TOOLS, TOOLS

HERE = Path(__file__).resolve().parent


def _resolve_workspace_placeholders(value, work):
    safe_name = re.sub(r'[^a-z0-9-]+', '-', work.name.lower()).strip('-') or 'workspace'
    if isinstance(value, str):
        return value.replace('{workspace}', str(work)).replace('{workspace_name}', safe_name)
    if isinstance(value, list):
        return [_resolve_workspace_placeholders(item, work) for item in value]
    if isinstance(value, dict):
        return {k: _resolve_workspace_placeholders(v, work) for k, v in value.items()}
    return value


def prepare(workspace, config, deadline, host_source):
    work = Path(workspace).resolve()
    settings = config.get('mcp')
    custom = (settings or {}).get('servers', config.get('task', {}).get('mcp_servers'))
    if settings is None and not custom:
        return {}
    settings = settings or {}
    control = work / 'control'
    control.mkdir(exist_ok=True)
    client = control / 'mcp-tools.py'
    source = HERE / 'tools.py'
    if client.exists() and client.read_bytes() != source.read_bytes():
        raise ValueError('Existing MCP client differs; preserve the prior workspace')
    if not client.exists():
        shutil.copyfile(source, client)
    metadata = custom or [{'serverName': 'research', 'transport': 'stdio', 'command': '/usr/bin/python3',
                           'args': [str(client), '--serve', '--workspace', str(work)]}]
    resolved = []
    for item in metadata:
        record = {}
        for key, value in item.items():
            if isinstance(value, list):
                value = [v.replace('{workspace}', str(work)).replace('{client_script}', str(client)) for v in value]
            elif isinstance(value, str):
                value = value.replace('{workspace}', str(work)).replace('{client_script}', str(client))
            record[key] = value
        resolved.append(record)
    metadata = resolved
    names = write_mcp_config(control / 'mcp.json', {'task': {'mcp_servers': metadata}}, work)
    if not names and settings.get('required', True):
        raise ValueError('Required MCP has no configured servers')
    capabilities = list(settings.get('tool_capabilities', []))
    if capabilities:
        if set(capabilities) - {tool['name'] for tool in TOOLS}:
            raise ValueError('Unknown registered MCP capability')
        resolved_binding = _resolve_workspace_placeholders(settings.get('binding', {}), work)
        binding = {**resolved_binding, 'deadline_epoch': deadline,
                   'gpu_mib': resolved_binding.get('gpu_mib', 0), 'tool_capabilities': capabilities}
        path = control / 'BASELINE_SUPPORT.json'
        if path.exists():
            existing = read_json(path)
            if (set(existing.get('tool_capabilities', [])) != set(capabilities) or
                any(existing.get(k) != v for k, v in resolved_binding.items()) or
                existing.get('gpu_mib', 0) != binding['gpu_mib']):
                raise ValueError('Existing task MCP binding differs; do not extend or replace it')
            deadline = min(deadline, existing['deadline_epoch'])
            binding = existing
        else:
            write_json(path, binding)
    elif not custom:
        raise ValueError('Standard research MCP requires explicit registered tool_capabilities')
    services = []
    if set(capabilities) & PUBLIC_TOOLS:
        python = settings['research_service_python']
        services.append({'name': 'research', 'command': [python, '-m', 'rsi_agent.host_tools.service', '--workspace', str(work)],
            'heartbeat': str(work / 'artifacts/mcp-search/service.json'),
            'pythonpath': settings.get('research_service_pythonpath'),
            'environment_file': settings.get('host_environment_file'),
            'credential_bindings': settings.get('credential_bindings', {})})
    if 'resources' in capabilities:
        registry = str(Path(settings['resource_registry']).resolve())
        services.append({'name': 'resources', 'command': [settings['resource_service_python'], '-m', 'rsi_ml.resources',
            '--workspace', str(work), '--registry', registry], 'pythonpath': str(Path(host_source) / 'src'),
            'heartbeat': str(work / 'artifacts/resources/service.json'),
            'environment_file': settings.get('host_environment_file'),
            'binding': {'path': str(control / 'RESOURCE_BINDING.json'),
                        'expected': {'registry_path': registry, 'deadline_epoch': binding['deadline_epoch']}}})
    if 'gpu_run' in capabilities or 'gpu_control' in capabilities or '3lc_run' in capabilities or '3lc_control' in capabilities:
        ops = [op for op, req in (
            ('gpu', ('gpu_run',)),
            ('gpu_control', ('gpu_run', 'gpu_control')),
            ('threelc', ('3lc_run',)),
            ('threelc_control', ('3lc_run', '3lc_control')),
        ) if any(cap in capabilities for cap in req)]
        services.append({'name':'gpu-worker','command':[settings['resource_service_python'],
            str(Path(host_source)/'rsi-host'),'worker','--workspace',str(work),
            '--operations',*ops,'--heartbeat',str(work/'artifacts/gpu-worker/service.json')],
            'pythonpath':str(Path(host_source)/'src'),
            'heartbeat':str(work/'artifacts/gpu-worker/service.json'),
            'environment_file':settings.get('host_environment_file')})
    result = {'config_path': str(control / 'mcp.json'), 'required_servers': sorted(names),
              'tool_timeout_ms': max(item.get('toolCallTimeoutMs', 300000) for item in metadata)}
    write_json(control / 'MCP_BINDING.json', {'servers': metadata, 'required_servers': sorted(names),
        'tool_capabilities': capabilities, 'deadline_epoch': deadline,
        'registry': settings.get('resource_registry'), 'configuration_source': 'CONFIG.mcp'})
    return {'mcp': result, 'services': services, 'effective_deadline_epoch': deadline,
            'resource_registry': settings.get('resource_registry'),
            'resource_references': settings.get('resource_references')}
