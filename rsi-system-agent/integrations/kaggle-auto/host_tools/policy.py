"""Budget and request receipts shared by the current public tool service."""
from pathlib import Path
import os
import signal
import subprocess
import time

from rsi_agent.host_tools.io import load, save


def run_bounded(command, end, **kwargs):
    """Own a child group, including browser/download children, under this deadline."""
    if time.time() >= end:
        raise TimeoutError('Original tool deadline exhausted')
    with subprocess.Popen(command, start_new_session=True, **kwargs) as process:
        try:
            out, err = process.communicate(timeout=max(.1, end-time.time()))
            return subprocess.CompletedProcess(command, process.returncode, out, err)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def policy(workspace):
    workspace = Path(workspace)
    value = load(workspace / 'control/BASELINE_SUPPORT.json')
    clock = workspace / 'control/CLOCK.json'
    if clock.exists():
        end = load(clock).get('research_deadline_epoch')
        if end:
            value['deadline_epoch'] = min(value['deadline_epoch'], end)
    window = workspace / '.engine/research-window.json'
    if window.exists():
        end = load(window).get('research_deadline_epoch')
        if end:
            value['deadline_epoch'] = min(value['deadline_epoch'], end)
    if time.time() >= value['deadline_epoch']:
        raise TimeoutError('Original support deadline exhausted')
    return value


def _begin(workspace, kind):
    workspace = Path(workspace)
    path = workspace / (kind + '_REQUEST.json')
    if not path.exists():
        return None
    request = load(path)
    rid = request.get('id')
    if not isinstance(rid, str) or not rid or not all(c.isalnum() or c in '-_' for c in rid):
        raise ValueError('Use a stable request id')
    record = workspace / 'control/support-receipts' / kind.lower() / (rid + '.json')
    response = workspace / (kind + '_RESPONSE.json')
    if record.exists():
        save(response, load(record))
        return None
    receipt = {'id': rid, 'status': 'running', 'request': request, 'started_epoch': time.time()}
    save(record, receipt)
    save(response, receipt)
    return request, record, response, receipt
