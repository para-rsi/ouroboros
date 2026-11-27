"""Minimal plugin protocol and manager for the RSI Controller.

Each plugin owns one coherent research or operational capability and hooks into
a small, fixed set of Controller lifecycle points. When `CONFIG["plugins"]` is
omitted, all built-in plugins load in deterministic order; for A/B ablations,
configs can pass a list of enabled plugin names or a `{name: bool | options}`
map, including external `module:Class` plugin specs.
"""
import importlib
import inspect
from pathlib import Path


class ControllerPlugin:
    """Base protocol for pluggable Controller capabilities."""

    name = ''

    def __init__(self, options=None):
        self.options = dict(options) if isinstance(options, dict) else {}

    def validate_config(self, config):
        pass

    def extend_schema(self, role, schema):
        pass

    def prompt_guidance(self, role, controller):
        return None

    def on_init(self, controller, resume):
        pass

    def on_prepare_inputs(self, controller, inputs_dir):
        pass

    def on_dispatch(self, controller, task, entry, allowed_sources, candidate_by_source):
        pass

    def on_start_turn(self, controller, owner, role, workspace, entry, spec):
        pass

    def on_build_executor_context(self, controller, tid, entry, work, context):
        pass

    def on_build_director_context(self, controller, context):
        pass

    def on_publish_live(self, controller, live_payload):
        pass

    def on_record_candidate(self, controller, tid, entry, result, candidate_record):
        pass

    def on_finish_return(self, controller, tid, entry, result):
        pass

    def on_validate_decision(self, controller, decision):
        pass

    def on_apply_decision(self, controller, decision):
        pass

    def on_tick(self, controller):
        pass

    def on_shutdown(self, controller):
        pass

    def source_file(self):
        try:
            path = inspect.getsourcefile(type(self))
            return Path(path).resolve() if path else None
        except TypeError:
            return None


def _import_symbol(spec):
    if ':' not in spec:
        raise ValueError('External plugin spec must be "module.path:ClassName": ' + str(spec))
    mod_name, attr_name = spec.split(':', 1)
    module = importlib.import_module(mod_name)
    obj = getattr(module, attr_name)
    if inspect.isclass(obj):
        return obj
    if callable(obj):
        return obj
    raise ValueError('Plugin target is not callable: ' + str(spec))


def _builtin_registry():
    from rsi_agent.plugins.archive_lineage import ArchiveLineagePlugin
    from rsi_agent.plugins.deanchor_inspirations import DeanchorInspirationsPlugin
    from rsi_agent.plugins.hard_gates import HardGatesPlugin
    from rsi_agent.plugins.mid_publisher import MidPublisherPlugin
    from rsi_agent.plugins.shared_cache import SharedCachePlugin
    from rsi_agent.plugins.tier_routing import TierRoutingPlugin
    from rsi_agent.plugins.transport_recovery import TransportRecoveryPlugin

    return [
        TierRoutingPlugin,
        ArchiveLineagePlugin,
        DeanchorInspirationsPlugin,
        HardGatesPlugin,
        MidPublisherPlugin,
        SharedCachePlugin,
        TransportRecoveryPlugin,
    ]


class PluginManager:
    """Deterministic registry and hook dispatcher for ControllerPlugins."""

    def __init__(self, plugins):
        self._plugins = list(plugins)
        self._by_name = {}
        for plugin in self._plugins:
            pname = getattr(plugin, 'name', '') or type(plugin).__name__
            if pname in self._by_name:
                raise ValueError('Duplicate controller plugin name: ' + pname)
            self._by_name[pname] = plugin

    @classmethod
    def from_config(cls, config):
        builtins = _builtin_registry()
        builtin_map = {p.name: p for p in builtins}
        spec = (config or {}).get('plugins')
        if spec is None:
            return cls([p() for p in builtins])
        if isinstance(spec, list):
            chosen = []
            for item in spec:
                if isinstance(item, str):
                    factory = builtin_map.get(item) or _import_symbol(item)
                    chosen.append(factory())
                elif isinstance(item, dict) and isinstance(item.get('name'), str):
                    name = item['name']
                    factory = builtin_map.get(name) or _import_symbol(name)
                    chosen.append(factory(item.get('options')))
                else:
                    raise ValueError('Each entry in CONFIG.plugins list must be a name or {name, options}')
            return cls(chosen)
        if isinstance(spec, dict):
            enabled = {p.name: {} for p in builtins}
            order = [p.name for p in builtins]
            extras = {}
            for name, setting in spec.items():
                if setting is False or setting is None:
                    enabled.pop(name, None)
                elif setting is True:
                    if name in builtin_map:
                        enabled[name] = {}
                    else:
                        extras[name] = {}
                        if name not in order:
                            order.append(name)
                elif isinstance(setting, dict):
                    if name in builtin_map:
                        enabled[name] = setting
                    else:
                        extras[name] = setting
                        if name not in order:
                            order.append(name)
                else:
                    raise ValueError('CONFIG.plugins value must be bool or options dict for: ' + str(name))
            chosen = []
            for name in order:
                if name in enabled:
                    chosen.append(builtin_map[name](enabled[name]))
                elif name in extras:
                    factory = _import_symbol(name)
                    chosen.append(factory(extras[name]))
            return cls(chosen)
        raise ValueError('CONFIG.plugins must be a list of plugin names or a {name: bool|options} mapping')

    def __iter__(self):
        return iter(self._plugins)

    def names(self):
        return [getattr(p, 'name', '') or type(p).__name__ for p in self._plugins]

    def has(self, name):
        return name in self._by_name

    def get(self, name):
        return self._by_name.get(name)

    def dispatch_hook(self, hook_name, *args, **kwargs):
        results = []
        for plugin in self._plugins:
            fn = getattr(plugin, hook_name, None)
            if fn is not None:
                results.append(fn(*args, **kwargs))
        return results

    def source_files(self):
        files = [Path(__file__).resolve()]
        for plugin in self._plugins:
            src = plugin.source_file()
            if src and src.is_file() and src not in files:
                files.append(src)
        return files
