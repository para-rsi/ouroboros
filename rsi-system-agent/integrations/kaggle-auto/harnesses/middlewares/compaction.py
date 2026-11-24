"""Structured research-aware context compaction middleware.

Unlike opaque CLI compaction that can lose verified paths, metrics, and failed
hypotheses (causing late-turn spin loops), this middleware deterministically
extracts verified observations (paths, numeric metrics, errors, tool ledger)
from compacted middle turns while retaining the initial task prompt and recent
turns verbatim.
"""
import json
import re

from rsi_agent.harnesses.middlewares.base import LoopMiddleware

_METRIC_RE = re.compile(
    r'\b(?:score|auc|rmse|mae|loss|accuracy|f1|gm|val_score|dev_score|public_score|metric)'
    r'\s*[:=]\s*[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?',
    re.IGNORECASE,
)
_PATH_RE = re.compile(r'(?:[\w./-]+\.(?:py|csv|parquet|json|zip|pt|pth|ckpt|md))\b')


def _estimate_tokens(messages):
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 4


def _summarize_dropped(dropped):
    tools_called = []
    metrics = []
    files = []
    errors = []
    for msg in dropped:
        role = msg.get('role')
        if role == 'assistant':
            for tc in msg.get('tool_calls') or []:
                name = tc.get('name', '?')
                tools_called.append(name)
        text = msg.get('content') or ''
        if isinstance(text, list):
            text = json.dumps(text, ensure_ascii=False)
        for m in _METRIC_RE.findall(text)[:6]:
            if m not in metrics:
                metrics.append(m)
        for p in _PATH_RE.findall(text)[:8]:
            if p not in files:
                files.append(p)
        if role == 'tool' and ('"error"' in text or '"is_error": true' in text.lower() or 'traceback' in text.lower()):
            snippet = text.strip().replace('\n', ' ')[:180]
            if snippet and len(errors) < 8:
                errors.append(snippet)
    tool_counts = {}
    for name in tools_called:
        tool_counts[name] = tool_counts.get(name, 0) + 1
    digest = {
        'compacted_message_count': len(dropped),
        'tool_call_counts': tool_counts,
        'observed_metrics': metrics[:20],
        'referenced_files': files[:30],
        'recent_errors': errors,
        'instruction': 'Compacted earlier turns deterministically. Re-read workspace files only if needed; do not repeat already-verified work.',
    }
    return {
        'role': 'user',
        'content': '[COMPACTION_DIGEST]\n' + json.dumps(digest, ensure_ascii=False, indent=2),
    }


class CompactionMiddleware(LoopMiddleware):
    name = 'compaction'

    def __init__(self, options=None):
        super().__init__(options)
        self.threshold_tokens = int(self.options.get('threshold_tokens', 120000))
        self.keep_recent = int(self.options.get('keep_recent', 8))

    def before_model(self, state, messages):
        est = max(int(state.get('last_input_tokens') or 0), _estimate_tokens(messages))
        if est < self.threshold_tokens:
            return messages
        return self.on_compact(state, messages)

    def on_compact(self, state, messages):
        if len(messages) <= self.keep_recent + 2:
            return messages
        # Always keep message[0] (initial task prompt) and the last keep_recent messages
        # aligned so we never orphan a tool result from its assistant tool_call.
        head = messages[:1]
        cut = len(messages) - self.keep_recent
        while cut > 1 and messages[cut].get('role') == 'tool':
            cut -= 1
        if cut <= 1:
            return messages
        dropped = messages[1:cut]
        tail = messages[cut:]
        state['compactions'] = state.get('compactions', 0) + 1
        return head + [_summarize_dropped(dropped)] + tail
