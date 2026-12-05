"""Project live Host snapshots and stage requests for verified delivery bytes."""

from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import re
import time

from ._host import identifier, locked, read_object, write_object
from .help_bridge import validate_redaction

_PACKAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_VERSION = re.compile(r"(?:[~<>=!]{0,2}[0-9][0-9A-Za-z.*!+_-]{0,23})(?:,\s*[~<>=!]{0,2}[0-9][0-9A-Za-z.*!+_-]{0,23})*")
_GPU = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .+_-]{0,39}")


def _account_role(value: str) -> str:
    if value not in ("main", "test"):
        raise ValueError("Expected a Host-bound main or test account role")
    return value


def _count(value: object, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid {field} counter in Host snapshot")
    return value


def _target_view(snapshot: dict) -> dict:
    gpu = snapshot.get("gpu")
    packages = snapshot.get("packages")
    if not isinstance(gpu, dict) or not isinstance(packages, dict):
        raise ValueError("Invalid target environment snapshot")
    name = gpu.get("name")
    if not isinstance(name, str) or not _GPU.fullmatch(name) or not validate_redaction(name):
        raise ValueError("Invalid accelerator name in Host snapshot")
    for package, version in packages.items():
        if (not _PACKAGE.fullmatch(package) or not validate_redaction(package)
                or not isinstance(version, str) or not _VERSION.fullmatch(version)
                or not validate_redaction(version)):
            raise ValueError("Invalid package restriction in Host snapshot")
    return {"gpu": {"name": name, "count": _count(gpu.get("count"), "GPU"),
                    "vram_mib_each": _count(gpu.get("vram_mib_each"), "VRAM")},
            "packages": dict(sorted(packages.items()))}


class LiveQuotaView:
    def __init__(
        self, *, competition: str, account: str, account_role: str, target_path: Path,
        quota_path: Path, mid_ledger_path: Path | None = None,
    ):
        self.competition = identifier(competition)
        self.account = account
        self.account_role = _account_role(account_role)
        self.target_path = Path(target_path)
        self.quota_path = Path(quota_path)
        self.mid_ledger_path = Path(mid_ledger_path) if mid_ledger_path is not None else None

    def _run_in_flight(self) -> int:
        ledger = read_object(self.mid_ledger_path, "MID ledger")
        items = ledger.get("items")
        if ledger.get("competition") != self.competition or not isinstance(items, dict):
            raise ValueError("MID ledger does not match the Host competition")
        references = set()
        for item_id, item in items.items():
            if (isinstance(item, dict) and item.get("phase") == "score_wait"
                    and item.get("account_name") == self.account):
                ref = item.get("submission_ref")
                references.add(("ref", str(ref)) if type(ref) in (int, str) and ref else ("item", item_id))
        return len(references)

    def read(self, *, now: float | None = None) -> dict:
        """Return the approved environment and UTC daily quota for one account."""
        now = time.time() if now is None else now
        today = datetime.fromtimestamp(now, timezone.utc).date()
        target_snapshot = read_object(self.target_path, "target environment")
        if target_snapshot.get("competition", self.competition) != self.competition:
            raise ValueError("Target environment does not match the Host competition")
        target = _target_view(target_snapshot)
        snapshot = read_object(self.quota_path, "public quota snapshot")
        if snapshot.get("competition") != self.competition:
            raise ValueError("Quota snapshot does not match the Host competition")
        account = snapshot
        if snapshot.get("pool_mode") is True:
            pool = snapshot.get("pool_accounts")
            if not isinstance(pool, list):
                raise ValueError("Invalid account pool in Host quota snapshot")
            rows = [row for row in pool if isinstance(row, dict) and row.get("name") == self.account]
            if len(rows) != 1:
                raise ValueError("Expected one quota entry for the Host account")
            account = rows[0]
        elif (snapshot.get("account_name") or snapshot.get("selected_account")) != self.account:
            raise ValueError("Quota snapshot does not match the Host account")

        checked = snapshot.get("checked_epoch")
        fresh = (type(checked) in (int, float) and math.isfinite(checked)
                 and 0 < checked <= now
                 and datetime.fromtimestamp(checked, timezone.utc).date() == today)
        available = (snapshot.get("status", "ready") == "ready" and account.get("eligible") is not False
                     and snapshot.get("source") not in ("fixed_daily_limit", "config_fallback"))
        status = "unavailable" if not available else ("current" if fresh else "stale")
        quota = {"date_utc": today.isoformat(), "status": status,
                 "used_today": None, "remaining_today": None,
                 "in_flight": None, "in_flight_scope": None}
        if available and fresh:
            quota["used_today"] = _count(account.get("used_today"), "used")
            quota["remaining_today"] = _count(account.get("remaining_today"), "remaining")
        if fresh and account.get("in_flight") is not None:
            quota.update(in_flight=_count(account["in_flight"], "in-flight"), in_flight_scope="account")
        elif self.mid_ledger_path is not None:
            quota.update(in_flight=self._run_in_flight(), in_flight_scope="run")
        return {"competition": self.competition, "account_role": self.account_role,
                "target": target, "quota": quota}


class SubmissionGate:
    """Validate and spool requests in private Host control directories."""

    def __init__(
        self, *, competition: str, account_role: str, control_root: Path, delivery_root: Path,
    ):
        self.competition = identifier(competition)
        self.account_role = _account_role(account_role)
        self.control_root = Path(control_root).resolve()
        self.delivery_root = Path(delivery_root).resolve()

    def _check(self, candidate_id: str) -> tuple[dict, Path]:
        validation = read_object(self.control_root / "validated" / f"{candidate_id}.json", "validation receipt")
        identity = {"competition": self.competition, "candidate_id": candidate_id}
        if any(validation.get(key) != value for key, value in identity.items()):
            raise PermissionError("Validation receipt does not match the candidate and competition")
        if (validation.get("valid") is not True or validation.get("compliance") != "passed"
                or validation.get("blacklisted") is not False):
            raise PermissionError("Candidate has no passing Host validation and compliance decision")
        validated_sha = validation.get("artifact_sha256")
        if not isinstance(validated_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", validated_sha):
            raise ValueError("Validation receipt requires a SHA-256 digest")
        binding = {**identity, "account_role": self.account_role, "artifact_sha256": validated_sha}
        if self.account_role == "main":
            try:
                approval = read_object(self.control_root / "approvals" / f"{candidate_id}.json", "approval lock")
            except ValueError:
                raise PermissionError("Main account submission requires a Host approval lock") from None
            if approval.get("approved") is not True or any(
                approval.get(key) != value for key, value in binding.items()
            ):
                raise PermissionError("Main account approval does not match the verified artifact")
        filename = identifier(validation.get("artifact_filename"))
        artifact = (self.delivery_root / candidate_id / filename).resolve()
        if not artifact.is_relative_to(self.delivery_root / candidate_id) or not artifact.is_file():
            raise ValueError("Delivery artifact is missing from the Host staging directory")
        try:
            with artifact.open("rb") as stream:
                delivery_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError:
            raise ValueError("Unable to read the staged delivery artifact") from None
        if delivery_sha != validated_sha:
            raise PermissionError("Staged delivery bytes differ from the validated SHA-256")
        return {"schema_version": 1, **binding, "artifact_filename": filename}, artifact

    def request_submission(self, candidate_id: str) -> dict:
        """Stage a structured request after all Host checks pass."""
        candidate_id = identifier(candidate_id)
        outbox = self.control_root / "submit" / candidate_id
        path = outbox / "SUBMIT_REQUEST.json"
        with locked(outbox / ".lock"):
            request, _ = self._check(candidate_id)
            if path.is_file():
                if read_object(path, "submission request") != request:
                    raise PermissionError("Candidate already has a different submission request")
            else:
                write_object(path, request)
        return request

    def verify_staged_request(self, candidate_id: str) -> tuple[dict, Path]:
        """Recheck approval and bytes at handoff to the Host's delivery process."""
        candidate_id = identifier(candidate_id)
        path = self.control_root / "submit" / candidate_id / "SUBMIT_REQUEST.json"
        queued = read_object(path, "submission request")
        current, artifact = self._check(candidate_id)
        if queued != current:
            raise PermissionError("Submission request differs from current Host validation")
        return current, artifact
