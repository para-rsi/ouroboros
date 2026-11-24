"""Declarative ToolPlugin protocol and registry for Host-bound MCP tools."""
import importlib
import inspect
import json
import os
from pathlib import Path
import time


def read_json_or_empty(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False))
    os.replace(temp, path)


def wait_file_response(path, end, request_id=None, terminal=False):
    while time.time() < end:
        try:
            record = read_json_or_empty(path)
        except ValueError:
            record = {}
        if (record
                and (request_id is None or record.get('id') == request_id)
                and (not terminal or record.get('status') not in ('running', 'pending'))):
            return record
        time.sleep(0.2)
    raise TimeoutError('No tool response within the original window')


def file_queue_request(workspace, kind, rid, args, end, *, terminal=False):
    """Standard Host-mediated request/response file protocol with receipt reuse."""
    receipt = read_json_or_empty(workspace / 'control/support-receipts' / kind.lower() / (rid + '.json'))
    if receipt:
        if receipt.get('request') != args:
            raise ValueError(
                'The request id already names different work; use a new id for changed arguments. '
                'For resources, omit id to generate one automatically.'
            )
        if terminal and receipt.get('status') in ('running', 'pending'):
            return wait_file_response(workspace / (kind + '_RESPONSE.json'), end, rid, terminal=True)
        return receipt
    path = workspace / (kind + '_REQUEST.json')
    response = workspace / (kind + '_RESPONSE.json')
    old = read_json_or_empty(path)
    previous = read_json_or_empty(response)
    if old:
        if old.get('id') == rid and old != args:
            raise ValueError(
                'The request id already names different work; use a new id for changed arguments. '
                'For resources, omit id to generate one automatically.'
            )
        if old.get('id') != rid and (previous.get('id') != old.get('id') or previous.get('status') in ('running', 'pending')):
            raise ValueError('The previous request is still owned by the host; inspect it before replacing it')
    if old != args:
        write_json_atomic(path, args)
    return wait_file_response(response, end, rid, terminal=terminal)


def schema(properties, required=()):
    return {'type': 'object', 'properties': properties, 'required': list(required)}


S = {'type': 'string'}
I = {'type': 'integer'}
A = {'type': 'array', 'items': S}


class ToolPlugin:
    """Base protocol for pluggable MCP tool bundles."""

    name = ''

    def tool_schemas(self):
        return []

    def capabilities(self):
        return {item['name'] for item in self.tool_schemas()}

    def check_health(self, workspace, active_caps, requested_tool=None):
        pass

    def invoke(self, workspace, tool, args, deadline):
        raise ValueError('Unsupported tool: ' + str(tool))

    def host_services(self, workspace, settings, binding, host_source, active_caps):
        return []


def _import_tool_plugin(spec):
    if ':' not in spec:
        raise ValueError('External tool plugin spec must be "module.path:ClassName": ' + str(spec))
    mod_name, attr_name = spec.split(':', 1)
    module = importlib.import_module(mod_name)
    obj = getattr(module, attr_name)
    if inspect.isclass(obj) or callable(obj):
        return obj
    raise ValueError('Tool plugin target is not callable: ' + str(spec))


def _builtin_tool_plugins():
    from rsi_agent.tool_plugins.gpu_pool import GpuPoolToolPlugin
    from rsi_agent.tool_plugins.mid_feedback import MidFeedbackToolPlugin
    from rsi_agent.tool_plugins.public_research import PublicResearchToolPlugin
    from rsi_agent.tool_plugins.threelc import ThreeLCToolPlugin

    return [
        PublicResearchToolPlugin(),
        GpuPoolToolPlugin(),
        ThreeLCToolPlugin(),
        MidFeedbackToolPlugin(),
    ]


class ToolPluginRegistry:
    """Unified registry of built-in and custom MCP ToolPlugins."""

    def __init__(self, plugins):
        self.plugins = list(plugins)
        self._tool_to_plugin = {}
        self._schemas = []
        for plugin in self.plugins:
            for item in plugin.tool_schemas():
                tname = item['name']
                if tname in self._tool_to_plugin:
                    raise ValueError('Duplicate MCP tool name across ToolPlugins: ' + tname)
                self._tool_to_plugin[tname] = plugin
                self._schemas.append(item)

    @classmethod
    def load(cls, extra_specs=None):
        plugins = _builtin_tool_plugins()
        seen = {p.name for p in plugins}
        for spec in (extra_specs or []):
            if isinstance(spec, ToolPlugin):
                if spec.name not in seen:
                    plugins.append(spec)
                    seen.add(spec.name)
            elif isinstance(spec, str):
                inst = _import_tool_plugin(spec)()
                if inst.name not in seen:
                    plugins.append(inst)
                    seen.add(inst.name)
            else:
                raise ValueError('Each mcp.tool_plugins entry must be a "module:Class" string')
        return cls(plugins)

    def all_schemas(self):
        return list(self._schemas)

    def all_names(self):
        return set(self._tool_to_plugin.keys())

    def plugin_for(self, tool_name):
        return self._tool_to_plugin.get(tool_name)

    def check_health(self, workspace, active_caps, requested_tool=None):
        for plugin in self.plugins:
            plugin.check_health(workspace, active_caps, requested_tool=requested_tool)

    def invoke(self, workspace, tool_name, args, deadline):
        plugin = self.plugin_for(tool_name)
        if plugin is None:
            raise ValueError('Unknown bound host tool')
        return plugin.invoke(workspace, tool_name, args, deadline)

    def host_services(self, workspace, settings, binding, host_source, active_caps):
        services = []
        worker_ops = []
        for plugin in self.plugins:
            for svc in plugin.host_services(workspace, settings, binding, host_source, active_caps):
                if svc.get('_merge_gpu_worker_ops'):
                    for op in svc['_merge_gpu_worker_ops']:
                        if op not in worker_ops:
                            worker_ops.append(op)
                else:
                    services.append(svc)
        if worker_ops:
            services.append({
                'name': 'gpu-worker',
                'command': [
                    settings['resource_service_python'],
                    str(Path(host_source) / 'rsi-host'),
                    'worker', '--workspace', str(workspace),
                    '--operations', *worker_ops,
                    '--heartbeat', str(workspace / 'artifacts/gpu-worker/service.json'),
                ],
                'heartbeat': str(workspace / 'artifacts/gpu-worker/service.json'),
                'environment_file': settings.get('host_environment_file'),
            })
        return services
