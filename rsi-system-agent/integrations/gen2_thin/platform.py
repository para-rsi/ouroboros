"""Queue submission intents while research continues and reconcile on GPU16."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from threading import Event, Thread
import time

from gen2_harness.contracts import local_path
from integrations.gen2_ops._host import identifier, locked, read_object, write_object
from integrations.gen2_ops.kaggle_account import KaggleProcess


def check_deployment_parity(binding):
    if binding.task.type == "csv":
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
    def __init__(self, private, evals, research_end, submission_end, *, bridge=None, fixture=False, tree=None):
        self.private, self.evals, self.bridge, self.fixture, self.tree = private, evals, bridge, fixture, tree
        self.research_end, self.submission_end = research_end, submission_end
        self.intents = private / "submit-intents"
        self.intents.mkdir(mode=0o700, exist_ok=True)
        self.stopped = Event()
        self.error = None

    def request(self, cid, action):
        if self.bridge is None and not self.fixture:
            raise PermissionError("this run has no platform submission destination")
        now = time.time()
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
        for path in self.intents.glob("*.json"):
            job = read_object(path, "platform intent")
            if job["phase"] != "queued":
                continue
            if self.fixture:
                write_object(path, {**job, "phase": "accepted", "source": "local_fixture"})
                continue
            if time.time() >= self.submission_end or (job["action"] == "mid" and time.time() >= self.research_end):
                write_object(path, {**job, "phase": "failed", "failure": "submission_window_closed"})
                continue
            if job["action"] == "final" and not (self.bridge.host / "FINAL_SELECTION_RECEIPT.json").is_file():
                continue
            row = self.evals.status(job["candidate_id"])
            try:
                result = self.bridge.enqueue(row["id"], job["action"], row["identity"], row["test_pred"])
            except (ValueError, PermissionError):
                write_object(path, {**job, "phase": "failed", "failure": "candidate_not_eligible"})
            else:
                write_object(path, {**job, "phase": "forwarded", "platform_job_id": result["id"]})
        if self.bridge:
            self.bridge.tick()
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
        return {"jobs": rows, "final_confirmation": confirmations, "consumer_error": self.error}
