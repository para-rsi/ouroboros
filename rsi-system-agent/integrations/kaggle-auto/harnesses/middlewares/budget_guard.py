"""Budget & deadline guard middleware for graceful wrap-up before hard SIGKILL."""
import time

from rsi_agent.harnesses.middlewares.base import LoopMiddleware


class BudgetGuardMiddleware(LoopMiddleware):
    name = 'budget_guard'

    def __init__(self, options=None):
        super().__init__(options)
        self.wrap_up_seconds = float(self.options.get('wrap_up_seconds', 90.0))
        self.wrap_up_turns = int(self.options.get('wrap_up_turns', 2))
        self._warned = False

    def before_model(self, state, messages):
        if self._warned:
            return messages
        deadline = state.get('deadline_epoch')
        max_turns = state.get('max_turns')
        turn = state.get('turn', 0)
        started = state.get('started_epoch')
        eff_wrap_s = self.wrap_up_seconds
        if deadline is not None and started is not None and deadline > started:
            eff_wrap_s = min(eff_wrap_s, max(10.0, (deadline - started) * 0.25))
        low_time = deadline is not None and (deadline - time.time()) <= eff_wrap_s
        low_turns = max_turns is not None and (max_turns - turn) <= self.wrap_up_turns
        if low_time or low_turns:
            self._warned = True
            rem_s = max(0, int(deadline - time.time())) if deadline is not None else None
            rem_t = max(0, max_turns - turn) if max_turns is not None else None
            notice = (
                f'[BUDGET_GUARD] Approaching turn/deadline boundary (remaining_seconds={rem_s}, '
                f'remaining_turns={rem_t}). Do not launch new long experiments; verify your best '
                'saved artifact and call submit_final_output with valid structured JSON now.'
            )
            return [*messages, {'role': 'user', 'content': notice}]
        return messages
