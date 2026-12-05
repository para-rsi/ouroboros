"""Optional integrations owned by the trusted Host."""
from datetime import datetime, timezone
import fcntl
from importlib import import_module
from pathlib import Path
from uuid import uuid4

from .contracts import stored_path, verify_delivery
from .gates import require
from .ledger import append


def host_tool(module: str, name: str):
    return getattr(import_module(module), name)


def request_help(root: Path, task: str, line: str, summary: str, *, hook=None) -> dict:
    """Trusted Host supplies a short, credential-free summary. The hook owns any notification."""
    now = datetime.now(timezone.utc)
    record = {'schema_version': 1, 'request_id': f'help-{task}-{uuid4().hex}', 'task_id': task,
              'line_id': line, 'status': 'open', 'created_at': now.isoformat(), 'created_epoch': now.timestamp(),
              'blocker_summary': summary, 'action_owner': 'operator_triage', 'requires_boss_approval': False,
              'auto_action_allowed': False, 'resolution': None, 'evidence_refs': []}
    control = root / 'control'
    control.mkdir(exist_ok=True)
    with (control / 'HELP_REQUESTS.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        append(control / 'HELP_REQUESTS.jsonl', record)
    if hook:
        hook(record)
    return record


def record_submission(ledger, candidate_id: str, send) -> dict:
    """Send a rechecked Host staging artifact with a stable, idempotent send ID."""
    finals = ledger.of('final')
    require(finals and candidate_id in finals[-1]['refs'] and callable(send),
            'submission needs a sealed seat and trusted sender')
    identity = finals[-1]['seats'][candidate_id]
    staged = stored_path(ledger.root, candidate_id, identity)
    verify_delivery(staged, identity)
    for prior in ledger.of('submission'):
        if prior['candidate_id'] == candidate_id:
            return prior
    pending = next((row for row in ledger.of('send') if row['candidate_id'] == candidate_id), None)
    if pending is None:
        ledger.log('send', candidate_id=candidate_id, send_id=uuid4().hex, identity=identity)
        pending = ledger.events[-1]
    require(pending['identity'] == identity, 'sealed delivery identity changed across sends')
    ack = send(staged, dict(identity), pending['send_id'])
    verify_delivery(staged, identity)
    require(isinstance(ack, dict) and ack.get('send_id') == pending['send_id'] and
            isinstance(ack.get('receipt_ref'), str) and ack['receipt_ref'].strip(),
            'platform receipt must confirm this Host send')
    require(not any(row['receipt_ref'] == ack['receipt_ref'] for row in ledger.of('submission')),
            'submission receipt has a different candidate')
    ledger.log('submission', candidate_id=candidate_id, send_id=pending['send_id'], identity=identity,
               receipt_ref=ack['receipt_ref'])
    return ledger.events[-1]
