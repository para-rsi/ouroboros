"""White-box Python Agent Loop HarnessPlugin with pluggable in-process middlewares."""
from pathlib import Path

from rsi_agent.bridge import read_json
from rsi_agent.harnesses.base import HarnessPlugin, classify_transient_error, read_tail_events

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SCRIPT = Path(__file__).resolve().with_name('thin_loop_runtime.py')


class ThinLoopHarness(HarnessPlugin):
    name = 'thin_loop'

    def required_native_keys(self, native_cfg):
        return ('host_source', 'python')

    def adapt_request(self, spec, request):
        native = dict(request['native'])
        native['thin_loop_script'] = str(RUNTIME_SCRIPT)
        native.setdefault('protocol', spec.get('protocol') or 'responses')
        if 'middlewares' in native:
            native['thin_loop_middlewares'] = native['middlewares']
        extra_paths = list(native.get('thin_loop_pythonpath') or [])
        readonly = list(request.get('readonly') or [])
        if str(PACKAGE_ROOT) not in readonly:
            readonly.append(str(PACKAGE_ROOT))
        for p in extra_paths:
            if p and str(p) not in readonly:
                readonly.append(str(p))
        return {**request, 'native': native, 'readonly': readonly}

    def classify_interruption(self, evidence_dir):
        evidence_dir = Path(evidence_dir)
        exit_path = evidence_dir / 'EXIT.json'
        receipt = read_json(exit_path) if exit_path.exists() else {}
        if receipt.get('failure') == 'THIN_LOOP_STRUCTURED_OUTPUT_MISSING':
            return 'structured_output_missing'
        if receipt.get('exit_code') == 0 or receipt.get('failure') == 'THIN_LOOP_MAX_TURNS':
            return None
        error = receipt.get('native_error')
        if not error:
            for event in read_tail_events(evidence_dir):
                if event.get('type') == 'result' and event.get('is_error') is True:
                    error = {'message': event.get('result', ''), 'status': event.get('api_error_status')}
        return classify_transient_error(error)
