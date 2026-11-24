"""Claude Code CLI HarnessPlugin."""
from pathlib import Path

from rsi_agent.bridge import read_json
from rsi_agent.harnesses.base import HarnessPlugin, classify_transient_error, read_tail_events


class ClaudeHarness(HarnessPlugin):
    name = 'claude'

    def required_native_keys(self, native_cfg):
        return ('host_source', 'claude', 'python')

    def classify_interruption(self, evidence_dir):
        evidence_dir = Path(evidence_dir)
        exit_path = evidence_dir / 'EXIT.json'
        receipt = read_json(exit_path) if exit_path.exists() else {}
        if receipt.get('exit_code') == 0 or receipt.get('failure') == 'CLAUDE_MAX_TURNS':
            return None
        error = receipt.get('native_error')
        if not error:
            for event in read_tail_events(evidence_dir):
                if event.get('type') == 'result':
                    error = None
                    if event.get('is_error') is True and isinstance(event.get('result'), str):
                        error = {'message': event['result'], 'status': event.get('api_error_status')}
        return classify_transient_error(error)
