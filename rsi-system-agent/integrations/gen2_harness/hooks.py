"""Optional integrations owned by the trusted Host."""
from datetime import datetime, timezone
import fcntl
from importlib import import_module
from pathlib import Path
from uuid import uuid4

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


def record_submission(ledger, candidate_id: str, receipt_ref: str) -> None:
    finals = ledger.of('final')
    require(receipt_ref and finals and candidate_id in finals[-1]['refs'], 'submission needs a sealed seat and receipt')
    prior = next((event for event in ledger.of('submission') if event['receipt_ref'] == receipt_ref), None)
    require(prior is None or prior['candidate_id'] == candidate_id, 'submission receipt has a different candidate')
    if prior is None:
        ledger.log('submission', candidate_id=candidate_id, receipt_ref=receipt_ref)
