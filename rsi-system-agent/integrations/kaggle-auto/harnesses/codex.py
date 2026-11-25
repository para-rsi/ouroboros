"""Codex CLI HarnessPlugin."""
from pathlib import Path

from rsi_agent.bridge import read_json
from rsi_agent.harnesses.base import (
    HarnessPlugin,
    classify_subscription_quota,
    classify_transient_error,
    read_tail_events,
)


class CodexHarness(HarnessPlugin):
    name = 'codex'

    def required_native_keys(self, native_cfg):
        return ('host_source', 'codex', 'python')

    def classify_interruption(self, evidence_dir):
        evidence_dir = Path(evidence_dir)
        exit_path = evidence_dir / 'EXIT.json'
        receipt = read_json(exit_path) if exit_path.exists() else {}
        if receipt.get('failure') == 'CODEX_STRUCTURED_OUTPUT_MISSING':
            return 'structured_output_missing'
        if receipt.get('exit_code') == 0:
            return None
        error = receipt.get('native_error')
        if not error:
            for event in read_tail_events(evidence_dir):
                kind = event.get('type')
                if kind == 'turn.failed':
                    error = event.get('error')
                elif kind == 'turn.completed':
                    error = None
        if not error:
            stderr_path = evidence_dir / 'stderr.log'
            if stderr_path.exists():
                try:
                    stderr_tail = stderr_path.read_text(errors='replace')[-4096:]
                    if stderr_tail.strip():
                        error = {'message': stderr_tail}
                except OSError:
                    pass
        if receipt.get('auth_mode') == 'chatgpt' and classify_subscription_quota(error):
            return 'subscription_quota'
        return classify_transient_error(error)
