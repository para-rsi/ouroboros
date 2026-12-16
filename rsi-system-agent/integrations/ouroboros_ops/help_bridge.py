"""Agent-facing requests and resume checks over the shared Host help ledger."""
from pathlib import Path
import re
from . import help_protocol as _hp
from ._host import identifier
_protocol = lambda: _hp
redact_text = lambda value, *, max_len=None: re.sub(r"\[REDACTED\]\]+", "[REDACTED]", _hp.redact_credentials(value, max_len=max_len))
validate_redaction = lambda value: isinstance(value, str) and " ".join(value.split()) == redact_text(value)
def _sid(v):
    if not validate_redaction(v):
        raise ValueError("Credential-shaped value in help identifier")
    return identifier(v)
class HelpBridge:
    def __init__(self, run_root):
        if (p := Path(run_root)).is_symlink():
            raise ValueError("Expected Host run directory")
        self.run_root = p.resolve()
    def request_help(self, **kw):
        rec, created = self.record_help(**kw)
        return {"request_id": rec["request_id"], "created": created, "requires_boss_approval": _hp.effective_requires_boss_approval(rec)}
    def record_help(self, *, task_id, invocation, reason, unblock_steps="", line_id=None, evidence_refs=None):
        tid, lid = _sid(task_id), _sid(task_id if line_id is None else line_id)
        if type(invocation) is not int or invocation < 1 or not isinstance(reason, str) or not reason.strip() or not isinstance(unblock_steps, str):
            raise ValueError("Invalid help request arguments")
        _sid(f"help-{tid}-{invocation}")
        rec = _hp.build_help_request(tid, {"native_invocations": invocation, "task": {"line_id": lid}}, {"reason": reason, "next_plan": unblock_steps, "plan_outcome": {"evidence_refs": evidence_refs}}, run_root=self.run_root)
        return _hp.append_scoped_help_request(self.run_root, rec, [lid, reason, unblock_steps, [r for r in (evidence_refs or ()) if isinstance(r, str)]])
    _recs = lambda self: _hp.load_help_requests(_hp.scoped_help_path(self.run_root), strict=True)
    check_unblock = lambda self, rid: self._unblock(next((r for r in self._recs() if r["request_id"] == _sid(rid)), None))
    mark_resumed = lambda self, rid: _hp.mark_help_resumed(self.run_root, _sid(rid))
    def current_unblock(self, *, task_id, invocation=None):
        _sid(task_id)
        if not (act := [r for r in self._recs() if r.get("task_id") == task_id and r["status"] != "resumed" and not r.get("superseded_by")]):
            return None
        rec = next((r for r in act if r["status"] == "open"), act[-1])
        return {**self._unblock(rec), "request_id": rec["request_id"]}
    @staticmethod
    def _unblock(rec):
        if rec is None:
            return {"status": "missing", "can_resume": False, "requires_boss_approval": False, "resume_hint": None}
        needs = _hp.effective_requires_boss_approval(rec)
        ok = rec["status"] in ("resolved", "resumed") and (rec.get("boss_approved") is True or not needs)
        return {"status": rec["status"], "can_resume": ok, "requires_boss_approval": needs, "resume_hint": rec.get("resume_hint") if ok else None}
