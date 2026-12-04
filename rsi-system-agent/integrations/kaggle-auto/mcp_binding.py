"""Materialize common MCP configuration via the declarative ToolPlugin registry.

Built-in and external ToolPlugins declare tool schemas, client handlers, and
Host support services. Standard built-in tools remain runnable via frozen
`control/mcp-tools.py`; external ToolPlugins declared in `CONFIG.mcp.tool_plugins`
register into `BASELINE_SUPPORT.json` and run seamlessly through the same MCP server.
"""
from pathlib import Path
import re
import shutil

from rsi_agent.bridge import read_json, write_json, write_mcp_config
from rsi_agent.tool_plugins.base import ToolPluginRegistry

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
    extra_tool_plugins = list(settings.get('tool_plugins') or [])
    registry = ToolPluginRegistry.load(extra_tool_plugins)
    control = work / 'control'
    control.mkdir(exist_ok=True)
    client = control / 'mcp-tools.py'
    source = HERE / 'tools.py'
    if client.exists() and client.read_bytes() != source.read_bytes():
        raise ValueError('Existing MCP client differs; preserve the prior workspace')
    if not client.exists():
        shutil.copyfile(source, client)
    if custom:
        metadata = custom
    elif extra_tool_plugins:
        python_cmd = settings.get('research_service_python') or config.get('native', {}).get('python') or '/usr/bin/python3'
        args = [str(client), '--serve', '--workspace', str(work)]
        plugin_pp = settings.get('tool_plugins_pythonpath') or settings.get('research_service_pythonpath')
        if plugin_pp:
            args.extend(['--pythonpath', str(plugin_pp)])
        metadata = [{'serverName': 'research', 'transport': 'stdio', 'command': python_cmd, 'args': args}]
    else:
        metadata = [{'serverName': 'research', 'transport': 'stdio', 'command': '/usr/bin/python3',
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
        if set(capabilities) - registry.all_names():
            raise ValueError('Unknown registered MCP capability')
        resolved_binding = _resolve_workspace_placeholders(settings.get('binding', {}), work)
        binding = {**resolved_binding, 'deadline_epoch': deadline,
                   'gpu_mib': resolved_binding.get('gpu_mib', 0), 'tool_capabilities': capabilities}
        if extra_tool_plugins:
            binding['tool_plugins'] = extra_tool_plugins
        path = control / 'BASELINE_SUPPORT.json'
        if path.exists():
            existing = read_json(path)
            if (set(existing.get('tool_capabilities', [])) != set(capabilities) or
                any(existing.get(k) != v for k, v in resolved_binding.items()) or
                existing.get('gpu_mib', 0) != binding['gpu_mib'] or
                list(existing.get('tool_plugins') or []) != list(binding.get('tool_plugins') or [])):
                raise ValueError('Existing task MCP binding differs; do not extend or replace it')
            deadline = min(deadline, existing['deadline_epoch'])
            binding = existing
        else:
            write_json(path, binding)
    elif not custom:
        raise ValueError('Standard research MCP requires explicit registered tool_capabilities')
    services = registry.host_services(work, settings, binding if capabilities else {}, host_source, capabilities)
    default_tool_timeout = int(settings.get('tool_timeout_ms', 960000))
    result = {'config_path': str(control / 'mcp.json'), 'required_servers': sorted(names),
              'tool_timeout_ms': max([default_tool_timeout, *(item.get('toolCallTimeoutMs', default_tool_timeout) for item in metadata)])}
    write_json(control / 'MCP_BINDING.json', {'servers': metadata, 'required_servers': sorted(names),
        'tool_capabilities': capabilities, 'tool_plugins': extra_tool_plugins, 'deadline_epoch': deadline,
        'registry': settings.get('resource_registry'), 'configuration_source': 'CONFIG.mcp'})
    return {'mcp': result, 'services': services, 'effective_deadline_epoch': deadline,
            'resource_registry': settings.get('resource_registry'),
            'resource_references': settings.get('resource_references')}
