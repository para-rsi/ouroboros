"""Middleware protocol and loader for the white-box thin_loop harness."""
import importlib
import inspect


class LoopMiddleware:
    """In-process lifecycle middleware inside thin_loop_runtime."""

    name = ''

    def __init__(self, options=None):
        self.options = dict(options) if isinstance(options, dict) else {}

    def before_model(self, state, messages):
        return messages

    def before_tool(self, state, tool_name, arguments):
        """Return (allow: bool, override_result: dict | None)."""
        return True, None

    def after_tool(self, state, tool_name, arguments, result):
        return result

    def on_compact(self, state, messages):
        return messages


def _builtin_middlewares():
    from rsi_agent.harnesses.middlewares.anti_spin import AntiSpinMiddleware
    from rsi_agent.harnesses.middlewares.budget_guard import BudgetGuardMiddleware
    from rsi_agent.harnesses.middlewares.compaction import CompactionMiddleware
    return {
        'compaction': CompactionMiddleware,
        'anti_spin': AntiSpinMiddleware,
        'budget_guard': BudgetGuardMiddleware,
    }


def _import_middleware(spec):
    if ':' not in spec:
        raise ValueError('Unknown thin_loop middleware (use built-in name or "module:Class"): ' + str(spec))
    mod_name, attr_name = spec.split(':', 1)
    module = importlib.import_module(mod_name)
    obj = getattr(module, attr_name)
    if inspect.isclass(obj) or callable(obj):
        return obj
    raise ValueError('Middleware target is not callable: ' + str(spec))


def load_middlewares(specs=None):
    builtins = _builtin_middlewares()
    if specs is None:
        return [builtins['compaction'](), builtins['anti_spin'](), builtins['budget_guard']()]
    chain = []
    for item in specs:
        if isinstance(item, str):
            factory = builtins.get(item) or _import_middleware(item)
            chain.append(factory())
        elif isinstance(item, dict) and isinstance(item.get('name'), str):
            name = item['name']
            factory = builtins.get(name) or _import_middleware(name)
            chain.append(factory(item.get('options')))
        else:
            raise ValueError('Middleware entry must be a name or {name, options}')
    return chain


class MiddlewareChain:
    def __init__(self, middlewares):
        self.middlewares = list(middlewares)

    def before_model(self, state, messages):
        for mw in self.middlewares:
            messages = mw.before_model(state, messages)
        return messages

    def before_tool(self, state, tool_name, arguments):
        for mw in self.middlewares:
            allow, override = mw.before_tool(state, tool_name, arguments)
            if not allow:
                return False, override
        return True, None

    def after_tool(self, state, tool_name, arguments, result):
        for mw in self.middlewares:
            result = mw.after_tool(state, tool_name, arguments, result)
        return result
