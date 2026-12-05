"""Optional integrations owned by the trusted Host."""
from importlib import import_module
from pathlib import Path
from uuid import uuid4

from integrations.gen2_ops.help_bridge import HelpBridge

from .contracts import stored_path, verify_delivery
from .gates import require


def host_tool(module: str, name: str):
    return getattr(import_module(module), name)


def request_help(root: Path, task: str, line: str, summary: str, *, hook=None) -> dict:
    """Record a legacy Host notification through the scoped help protocol."""
    record, created = HelpBridge(root).record_help(task_id=task, invocation=1, line_id=line, reason=summary)
    if created and hook:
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
