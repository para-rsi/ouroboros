"""Anti-spin middleware: detects repetitive polling, identical failed commands, and broad scans."""
import json

from rsi_agent.harnesses.middlewares.base import LoopMiddleware


class AntiSpinMiddleware(LoopMiddleware):
    name = 'anti_spin'

    def __init__(self, options=None):
        super().__init__(options)
        self.max_identical = int(self.options.get('max_identical', 3))
        self.window = int(self.options.get('window', 10))
        self._recent = []

    @staticmethod
    def _signature(tool_name, arguments):
        try:
            canon = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
        except TypeError:
            canon = str(arguments)
        return (tool_name, canon)

    def before_tool(self, state, tool_name, arguments):
        if tool_name == 'submit_final_output':
            return True, None
        sig = self._signature(tool_name, arguments)
        repeats = sum(1 for item in self._recent[-self.window:] if item == sig)
        self._recent.append(sig)
        if repeats >= self.max_identical:
            state['spin_blocks'] = state.get('spin_blocks', 0) + 1
            hint = 'Repeated identical tool call blocked by AntiSpinMiddleware.'
            if 'gpu_control' in tool_name:
                hint += ' Pass wait_seconds (e.g. 300..900) on gpu_control(action=status) instead of tight-polling.'
            else:
                hint += ' Change arguments, inspect prior output, or proceed to the next research step.'
            return False, {'is_error': True, 'error': 'anti_spin_blocked', 'message': hint, 'repeats': repeats + 1}
        return True, None

    def after_tool(self, state, tool_name, arguments, result):
        if 'gpu_control' in tool_name and isinstance(arguments, dict):
            if arguments.get('action') == 'status' and not arguments.get('wait_seconds'):
                if isinstance(result, dict):
                    result = {
                        **result,
                        '_middleware_hint': 'For long-running GPU jobs, pass wait_seconds=300..900 instead of tight-polling.',
                    }
        return result
