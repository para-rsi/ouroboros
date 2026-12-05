"""Agent-facing requests and resume checks over the shared Host help ledger."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import re

from ._host import identifier


@lru_cache(maxsize=1)
def _protocol():
    # In a checkout, bind the logger to this checkout even with another Agent installed.
    source = Path(__file__).resolve().parents[1] / "kaggle-auto" / "help_protocol.py"
    if source.is_file():
        spec = importlib.util.spec_from_file_location("_gen2_help_protocol", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    from rsi_agent import help_protocol

    return help_protocol


def redact_text(value: str, *, max_len: int | None = None) -> str:
    cleaned = _protocol().redact_credentials(value, max_len=max_len)
    # A previously redacted header can pick up an extra closing bracket on a second pass.
    return re.sub(r"\[REDACTED\]\]+", "[REDACTED]", cleaned)


def validate_redaction(value: str) -> bool:
    """Check text with the same credential matcher used for storage."""
    return isinstance(value, str) and " ".join(value.split()) == redact_text(value)


def _safe_identifier(value: str) -> str:
    if not validate_redaction(value):
        raise ValueError("Credential-shaped value in a help identifier")
    return identifier(value)


class HelpBridge:
    def __init__(self, run_root: str | Path):
        # Legacy callers explicitly pass <competition>/run.
        path = Path(run_root)
        if path.is_symlink():
            raise ValueError("Expected the Host run directory itself")
        self.run_root = path.resolve()

    def request_help(
        self, *, task_id: str, invocation: int, reason: str, unblock_steps: str = "",
        line_id: str | None = None, evidence_refs: list[str] | None = None,
    ) -> dict:
        """Open a help request. Task and invocation are bound by the Host."""
        record, created = self.record_help(task_id=task_id, invocation=invocation, reason=reason,
                                           unblock_steps=unblock_steps, line_id=line_id, evidence_refs=evidence_refs)
        return {"request_id": record["request_id"], "created": created,
                "requires_boss_approval": _protocol().effective_requires_boss_approval(record)}

    def record_help(
        self, *, task_id: str, invocation: int, reason: str, unblock_steps: str = "",
        line_id: str | None = None, evidence_refs: list[str] | None = None,
    ) -> tuple[dict, bool]:
        """Return the stored record for trusted Host notifications."""
        task_id = _safe_identifier(task_id)
        line_id = _safe_identifier(line_id) if line_id is not None else task_id
        if type(invocation) is not int or invocation < 1:
            raise ValueError("Expected a positive invocation number")
        _safe_identifier(f"help-{task_id}-{invocation}")
        if not isinstance(reason, str) or not reason.strip() or not isinstance(unblock_steps, str):
            raise ValueError("Expected a reason and optional unblock steps")

        protocol = _protocol()
        try:
            record = protocol.build_help_request(
                task_id, {"native_invocations": invocation, "task": {"line_id": line_id}},
                {"reason": reason, "next_plan": unblock_steps,
                 "plan_outcome": {"evidence_refs": evidence_refs}},
                run_root=self.run_root,
            )
            refs = [ref for ref in evidence_refs if isinstance(ref, str)] if isinstance(evidence_refs, list) else []
            record, created = protocol.append_scoped_help_request(
                self.run_root, record, [line_id, reason, unblock_steps, refs],
            )
        except (OSError, ValueError):
            raise ValueError("Unable to record help request in the Host ledger") from None
        return record, created

    def check_unblock(self, request_id: str) -> dict:
        """Read the latest folded operator decision for one request."""
        request_id = _safe_identifier(request_id)
        return self._unblock(next((row for row in self._records() if row['request_id'] == request_id), None))

    def current_unblock(self, *, task_id: str, invocation: int | None = None) -> dict | None:
        _safe_identifier(task_id)
        active = [row for row in self._records() if row.get('task_id') == task_id
                  and row['status'] != 'resumed' and not row.get('superseded_by')]
        if active:
            # An earlier unresolved blocker survives a new parent invocation.
            record = next((row for row in active if row['status'] == 'open'), active[-1])
            return {**self._unblock(record), 'request_id': record['request_id']}
        return None

    def mark_resumed(self, request_id):
        _protocol().mark_help_resumed(self.run_root, _safe_identifier(request_id))

    def _records_path(self):
        return _protocol().scoped_help_path(self.run_root)

    def _records(self):
        protocol = _protocol()
        try:
            return protocol.load_help_requests(protocol.scoped_help_path(self.run_root), strict=True)
        except (OSError, ValueError):
            raise ValueError("Unable to read the Host help ledger") from None

    @staticmethod
    def _unblock(record):
        if record is not None:
            needs_approval = _protocol().effective_requires_boss_approval(record)
            approved = record.get("boss_approved") is True
            can_resume = record["status"] in ("resolved", "resumed") and (approved or not needs_approval)
            return {
                "status": record["status"], "can_resume": can_resume,
                "requires_boss_approval": needs_approval,
                "resume_hint": record.get("resume_hint") if can_resume else None,
            }
        return {"status": "missing", "can_resume": False,
                "requires_boss_approval": False, "resume_hint": None}
