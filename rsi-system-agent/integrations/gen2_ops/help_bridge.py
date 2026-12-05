"""Agent-facing requests and resume checks over the shared Host help ledger."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import re

from ._host import identifier


@lru_cache(maxsize=1)
def _protocol():
    # In a checkout, bind the logger to this checkout even with another Agent installed.
    source = Path(__file__).resolve().parents[1] / "kaggle-auto" / "director_help.py"
    if source.is_file():
        spec = importlib.util.spec_from_file_location("_gen2_director_help", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    from rsi_agent import director_help

    return director_help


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
        self.run_root = Path(run_root)

    def _ledger(self) -> Path:
        path = _protocol().resolve_jsonl_path(self.run_root)
        if path.name != "HELP_REQUESTS.jsonl" or path.parent.name != "control":
            raise ValueError("Expected a run root or a control/HELP_REQUESTS.jsonl ledger")
        return path

    def request_help(
        self, *, task_id: str, invocation: int, reason: str, unblock_steps: str = "",
        line_id: str | None = None, evidence_refs: list[str] | None = None,
    ) -> dict:
        """Open a help request. Task and invocation are bound by the Host."""
        task_id = _safe_identifier(task_id)
        line_id = _safe_identifier(line_id) if line_id is not None else task_id
        if type(invocation) is not int or invocation < 1:
            raise ValueError("Expected a positive invocation number")
        _safe_identifier(f"help-{task_id}-{invocation}")
        if not isinstance(reason, str) or not reason.strip() or not isinstance(unblock_steps, str):
            raise ValueError("Expected a reason and optional unblock steps")

        path = self._ledger()
        protocol = _protocol()
        try:
            # Surface corruption before adding a request, using the operator CLI's strict fold.
            existing = protocol.load_help_requests(path, strict=True)
            record = protocol.build_help_request(
                task_id, {"native_invocations": invocation, "task": {"line_id": line_id}},
                {"reason": reason, "next_plan": unblock_steps,
                 "plan_outcome": {"evidence_refs": evidence_refs}},
                run_root=path.parent.parent,
            )
            previous = next((row for row in existing if row["request_id"] == record["request_id"]), None)
            if previous is None:
                record, created = protocol.append_help_request(
                    path.parent.parent, {**record, "boss_approved": False},
                )
            else:
                record, created = previous, False
        except (OSError, ValueError):
            raise ValueError("Unable to record help request in the Host ledger") from None
        return {"request_id": record["request_id"], "created": created,
                "requires_boss_approval": protocol.effective_requires_boss_approval(record)}

    def check_unblock(self, request_id: str) -> dict:
        """Read the latest folded operator decision for one request."""
        request_id = _safe_identifier(request_id)
        protocol = _protocol()
        try:
            records = protocol.load_help_requests(self._ledger(), strict=True)
        except (OSError, ValueError):
            raise ValueError("Unable to read the Host help ledger") from None
        for record in records:
            if record["request_id"] != request_id:
                continue
            needs_approval = protocol.effective_requires_boss_approval(record)
            approved = record.get("boss_approved") is True
            can_resume = record["status"] in ("resolved", "resumed") and (approved or not needs_approval)
            return {
                "status": record["status"], "can_resume": can_resume,
                "requires_boss_approval": needs_approval,
                "resume_hint": record.get("resume_hint") if can_resume else None,
            }
        return {"status": "missing", "can_resume": False,
                "requires_boss_approval": False, "resume_hint": None}
