"""Run an owned GPU command and recover each declared output, including on failure."""
import json
from pathlib import Path
import re
import sys
import time
import urllib.request


def gpu(payload):
    request = urllib.request.Request('http://gpu52.rsi/', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)
    if not result.get('ok'):
        raise RuntimeError(str(result))
    return result


def emit(event):
    print(json.dumps(event), flush=True)


def clean_log(text):
    lines = []
    for line in text.splitlines():
        if re.search(r'authorization:|bearer\s|api[_-]?key\s*[=:]|token=', line, re.I):
            lines.append('[credential-like log line omitted]')
        else:
            lines.append(re.sub(r'https?://[^\s]+\?[^\s]+', '[URL query omitted]', line))
    return '\n'.join(lines)


def run(config, call=gpu, report=emit):
    job = config['job']; receipt = None; state = {}; failure = None; phase = 'push'
    try:
        if config['push_paths']:
            call({'op': 'push', 'paths': config['push_paths']})
        phase = 'start'
        receipt = call({'op': 'start', 'name': job, 'command': config['command']})
        report({'stage': 'started', 'receipt': receipt})
        phase = 'execution'
        while time.time() < config['deadline'] - 10:
            state = call({'op': 'status', 'name': job})
            if state.get('ActiveState') not in ('active', 'activating'):
                break
            time.sleep(2)
        else:
            raise TimeoutError('GPU job deadline reached')
        if str(state.get('ExecMainStatus')) != '0':
            failure = {'stage': 'execution', 'exit_code': state.get('ExecMainStatus')}
    except Exception as error:
        failure = {'stage': phase, 'error_type': type(error).__name__}
    pulled, missing = [], []
    log_error = None
    if receipt is not None:
        if failure:
            try: call({'op': 'stop', 'name': job})
            except Exception: pass
        try:
            logs = call({'op': 'logs', 'name': job})
            report({'stage': 'logs', 'result': {**{k:logs.get(k) for k in ('ActiveState','SubState','ExecMainStatus')},
                                               'stdout':clean_log(logs.get('stdout','')),
                                               'stderr':clean_log(logs.get('stderr',''))}})
        except Exception as error:
            log_error = type(error).__name__
        for path in config['outputs']:
            try:
                call({'op': 'pull', 'paths': [path]})
                pulled.append(path)
            except Exception as error:
                missing.append({'path': path, 'error_type': type(error).__name__})
    is_error = failure is not None or bool(missing)
    result = {'type':'result','subtype':'error' if is_error else 'success','is_error':is_error,
              'unit':(receipt or {}).get('unit'),'execution_ok':failure is None,
              'execution_failure':failure,'outputs_pulled':pulled,'outputs_failed':missing,
              'log_read_error':log_error,
              'artifact_note':'Copied files are available outputs; this does not certify their validity or model quality.'}
    report(result)
    return result


if __name__ == '__main__':
    config = json.loads(Path(sys.argv[1]).read_text())
    raise SystemExit(1 if run(config)['is_error'] else 0)
