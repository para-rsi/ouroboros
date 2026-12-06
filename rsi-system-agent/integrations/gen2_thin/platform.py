"""Queue submission intents while research continues and reconcile on GPU16."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from threading import Event, Thread
import time

from gen2_harness.contracts import local_path
from integrations.gen2_ops._host import identifier, locked, read_object, write_object
from integrations.gen2_ops.kaggle_account import KaggleProcess

REVOCATION_RE = re.compile(
    r"(?i)(submissions_disabled|account_suspended|submission_revoked|revoked|invalidated|"
    r"disqualified|banned|http[_\s-]*403|403\s+forbidden)"
)


class SubmitCircuitBreakerError(PermissionError):
    def __init__(self, reason: str, *, submission_id: str | None = None):
        super().__init__(f"submit_circuit_breaker_open: {reason}")
        self.error_code = "submit_circuit_breaker_open"
        self.http_status = 403
        self.retryable = False
        self.reason = reason
        self.submission_id = submission_id


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def detect_revocation_signal(text: str | None) -> str | None:
    if not text:
        return None
    m = REVOCATION_RE.search(str(text))
    if not m:
        return None
    return m.group(0).lower().replace(" ", "_")


def check_deployment_parity(binding):
    if binding.task.type in ("csv", "direct_zip"):
        return
    rules = binding.task.type_c
    parity = rules.get("deployment_parity_receipt")
    if parity not in dict(binding.lock.files):
        raise ValueError("Type C needs a frozen deployment parity receipt")
    binding.lock.verify()
    view = read_object(local_path(binding.root, parity), "Kaggle offline runtime receipt")
    keys = ("python", "accelerator", "accelerator_count", "submission_filename")
    if (not isinstance(rules.get("runtime"), dict) or any(key not in rules["runtime"] or
            view.get(key) != rules["runtime"][key] for key in keys)
            or view["submission_filename"] != binding.task.submission_filename
            or view.get("competition") != binding.task.competition or view.get("internet") is not False
            or view.get("verified") is not True or not view.get("kernel_ref")
            or type(view.get("kernel_version")) is not int or view["kernel_version"] < 1
            or not view.get("first_batch_ok")
            or view.get("sources") != rules.get("approved_sources") or not view.get("offline_wheels_verified")):
        raise ValueError("Type C parity receipt differs from the frozen target")
    for used, limit in (("peak_rss_gib", "memory_gib"), ("peak_disk_gib", "disk_gib"),
                        ("estimated_full_seconds", "wall_seconds")):
        measured, allowed = view.get(used), rules["runtime"].get(limit)
        if any(type(value) not in (int, float) or not isfinite(value) for value in (measured, allowed)):
            raise ValueError("Type C parity receipt is missing resource measurements")
        if not 0 < measured < allowed:
            raise ValueError("Type C runtime probe has no resource margin")
    if rules.get("require_gpu") and (type(view["accelerator_count"]) is not int or view["accelerator_count"] < 1):
        raise ValueError("Type C requires a verified GPU runtime")
    if view.get("working_output") != "/kaggle/working/" + binding.task.submission_filename:
        raise ValueError("Type C parity receipt uses the wrong output path")


def kaggle_platform(private, config):
    return KaggleProcess(config["platform_python"], config["research_host"], config["accounts_file"],
                         outbox=private / "kaggle-outbox", selection_evidence=config.get("selection_evidence"))


class Submissions:
    def __init__(self, private, evals, research_end, submission_end, *, bridge=None, fixture=False, tree=None,
                 on_circuit_breaker=None, clock=time.time):
        self.private, self.evals, self.bridge, self.fixture, self.tree = private, evals, bridge, fixture, tree
        self.research_end, self.submission_end = research_end, submission_end
        self.on_circuit_breaker = on_circuit_breaker
        self.clock = clock
        self.intents = private / "submit-intents"
        self.intents.mkdir(mode=0o700, exist_ok=True)
        self.breaker_path = private / "SUBMIT_CIRCUIT_BREAKER.json"
        self.stopped = Event()
        self.error = None

    def circuit_breaker(self) -> dict:
        if self.breaker_path.is_file():
            try:
                doc = read_object(self.breaker_path, "submit circuit breaker")
                if isinstance(doc, dict) and "open" in doc:
                    return doc
            except (OSError, ValueError):
                pass
        return {"open": False, "reason": None, "ts_utc": None, "submission_id": None}

    def trip_circuit_breaker(self, reason: str, *, submission_id: str | None = None) -> dict:
        with locked(self.breaker_path.with_suffix(".lock")):
            current = self.circuit_breaker()
            if current.get("open") is True:
                return current
            state = {
                "open": True,
                "reason": str(reason or "platform_revocation")[:240],
                "ts_utc": _utc_iso(self.clock()),
                "submission_id": str(submission_id) if submission_id is not None else None,
            }
            write_object(self.breaker_path, state)
        if self.on_circuit_breaker is not None:
            self.on_circuit_breaker(state)
        return state

    def inspect_platform_response(self, payload, *, submission_id: str | None = None) -> dict | None:
        """Inspect a platform exception or status dict for revocation/ban signals; trip breaker if detected."""
        candidates = []
        if isinstance(payload, BaseException):
            candidates.append(str(payload))
            if getattr(payload, "http_status", None) == 403 or getattr(payload, "status", None) == 403:
                candidates.append("http_403")
        elif isinstance(payload, dict):
            for key in ("blocked_reason", "error", "failure", "status", "phase", "message", "detail"):
                val = payload.get(key)
                if val:
                    candidates.append(str(val))
            if payload.get("submissions_disabled") is True:
                candidates.append("submissions_disabled")
            if payload.get("account_suspended") is True:
                candidates.append("account_suspended")
            if payload.get("http_status") == 403 or payload.get("status_code") == 403:
                candidates.append("http_403")
            if submission_id is None:
                submission_id = payload.get("ref") or payload.get("id") or payload.get("platform_job_id")
        else:
            candidates.append(str(payload or ""))

        for text in candidates:
            hit = detect_revocation_signal(text)
            if hit:
                return self.trip_circuit_breaker(text[:240], submission_id=submission_id)
        return None

    def request(self, cid, action):
        breaker = self.circuit_breaker()
        if breaker.get("open") is True:
            raise SubmitCircuitBreakerError(
                breaker.get("reason") or "platform_revocation",
                submission_id=breaker.get("submission_id"),
            )
        if self.bridge is None and not self.fixture:
            raise PermissionError("this run has no platform submission destination")
        now = self.clock()
        if action not in ("mid", "final") or now >= self.submission_end or (
                action == "mid" and now >= self.research_end):
            raise ValueError("submission window closed")
        row = self.evals.status(cid)
        if row["state"] != "scored" or not row.get("delivery"):
            raise ValueError("submission requires accepted delivery checks")
        job = sha256(json.dumps([identifier(cid), action]).encode()).hexdigest()[:32]
        path = self.intents / f"{job}.json"
        with locked(path.with_suffix(".lock")):
            if not path.exists():
                write_object(path, dict(id=job, candidate_id=cid, action=action, phase="queued", created_at=now))
        return {"job_id": job, "state": "queued"}

    def tick(self):
        breaker = self.circuit_breaker()
        for path in self.intents.glob("*.json"):
            job = read_object(path, "platform intent")
            if job["phase"] != "queued":
                continue
            if breaker.get("open") is True:
                write_object(path, {**job, "phase": "failed", "failure": "submit_circuit_breaker_open"})
                continue
            if self.fixture:
                write_object(path, {**job, "phase": "accepted", "source": "local_fixture"})
                continue
            if self.clock() >= self.submission_end or (job["action"] == "mid" and self.clock() >= self.research_end):
                write_object(path, {**job, "phase": "failed", "failure": "submission_window_closed"})
                continue
            if job["action"] == "final" and not (self.bridge.host / "FINAL_SELECTION_RECEIPT.json").is_file():
                continue
            row = self.evals.status(job["candidate_id"])
            try:
                result = self.bridge.enqueue(row["id"], job["action"], row["identity"], row["test_pred"])
            except (ValueError, PermissionError, RuntimeError) as exc:
                tripped = self.inspect_platform_response(exc, submission_id=job["id"])
                failure = "submit_circuit_breaker_open" if tripped else "candidate_not_eligible"
                write_object(path, {**job, "phase": "failed", "failure": failure})
                if tripped:
                    breaker = tripped
            else:
                write_object(path, {**job, "phase": "forwarded", "platform_job_id": result["id"]})
        if self.bridge:
            try:
                self.bridge.tick()
            except (OSError, ValueError, RuntimeError) as exc:
                self.inspect_platform_response(exc)
                raise
            for item in (self.bridge.submission_status() or {}).get("items", []):
                self.inspect_platform_response(item)
            if self.tree:
                from .board import write_late_scores
                write_late_scores(self.tree, self.private.name, self.bridge.public_results(), self.bridge.task.metric)

    def start(self):
        def consume():
            while not self.stopped.is_set() and time.time() < self.submission_end:
                try:
                    self.tick()
                    self.error = None
                except (OSError, ValueError, RuntimeError):
                    self.error = "platform_consumer_error"
                self.stopped.wait(3 if self.fixture else 15)
        thread = Thread(target=consume, name="gen2-platform", daemon=True)
        thread.start()
        return thread

    def status(self):
        rows = [read_object(path, "platform intent") for path in self.intents.glob("*.json")]
        confirmations = []
        platform = {}
        if self.bridge:
            platform = {row["id"]: row for row in self.bridge.submission_status()["items"]}
            file = self.bridge.host / "PLATFORM_FINAL_CONFIRMATION.json"
            if file.is_file():
                confirmations = [{**row, "remediation_deadline": self.submission_end if row["unconfirmed_seats"] else None}
                                 for row in read_object(file, "platform confirmation")["accounts"]]
        confirmed = {ref for row in confirmations for ref in row["confirmed_refs"]}
        accepted = {"dataset_wait", "kernel_wait", "score_wait", "submitted", "accepted"}
        for row in rows:
            receipt = platform.get(row.get("platform_job_id"), {})
            if receipt:
                phase = receipt["phase"]
                if receipt.get("ref") in confirmed and row["action"] == "final":
                    phase = "confirmed_final"
                elif receipt.get("ref") and phase in accepted:
                    phase = "accepted"
                row.update(ref=receipt.get("ref"), stage=receipt["phase"], phase=phase,
                           public_score=receipt.get("public_score"), blocked_reason=receipt.get("blocked_reason"))
        if self.bridge and not confirmations and (seal := self.bridge.host / "FINAL_SELECTION_RECEIPT.json").is_file():
            confirmations = [{"account": self.bridge.policy.selected_account, "confirmed_refs": [],
                              "status": "unconfirmed", "remediation_deadline": self.submission_end,
                              "unconfirmed_seats": read_object(seal, "final seal")["refs"], "observations": []}]
        return {
            "jobs": rows,
            "final_confirmation": confirmations,
            "consumer_error": self.error,
            "circuit_breaker": self.circuit_breaker(),
        }
