"""Optional integrations owned by the trusted Host."""
from importlib import import_module
from pathlib import Path
from uuid import uuid4

from integrations.gen2_ops.help_bridge import HelpBridge
from integrations.gen2_ops.live_quota_and_submit import submission_kind as validate_kind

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


def submission_identity(ledger, candidate_id, kind, identity=None):
    if validate_kind(kind) == 'mid':
        require(identity is not None, 'MID submission requires a locally qualified candidate')
        return identity
    finals = ledger.of('final')
    require(finals and candidate_id in finals[-1]['refs'], 'submission needs a sealed seat')
    return finals[-1]['seats'][candidate_id]


def record_submission(ledger, candidate_id: str, send, *, submission_kind='final', identity=None):
    """Send one immutable delivery per candidate and submission kind."""
    require(callable(send), 'submission needs a trusted sender')
    identity = submission_identity(ledger, candidate_id, submission_kind, identity)
    staged = stored_path(ledger.root, candidate_id, identity)
    verify_delivery(staged, identity)

    def match(row):
        return row['candidate_id'] == candidate_id and row.get('submission_kind', 'final') == submission_kind

    if prior := next(filter(match, ledger.of('submission')), None):
        return prior
    pending = next(filter(match, ledger.of('send')), None)
    if pending is None:
        ledger.log('send', candidate_id=candidate_id, send_id=uuid4().hex, identity=identity,
                   submission_kind=submission_kind)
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
               receipt_ref=ack['receipt_ref'], submission_kind=submission_kind)
    return ledger.events[-1]
