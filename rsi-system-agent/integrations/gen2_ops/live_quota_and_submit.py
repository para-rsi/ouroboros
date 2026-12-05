"""Project live Host snapshots and stage requests for verified delivery bytes."""

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import re
import tempfile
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
        # TODO: accept producer-bound legacy account snapshots and explicit pool collection failures.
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


def _private_targets(value: object) -> dict:
    if not isinstance(value, dict) or value.keys() - {"notebook", "dataset", "model"}:
        raise ValueError("Expected Host notebook, dataset, or model target metadata")
    if any(not isinstance(target, dict) or target.get("is_private") is not True
           for target in value.values()):
        raise PermissionError("Every declared upload target must have boolean is_private=true")
    return deepcopy(value)


class SubmissionGate:
    """Spool requests and hand frozen bytes to the final Host platform account."""

    def __init__(
        self, *, competition: str, account_role: str, control_root: Path, delivery_root: Path,
        account: str | None = None,
    ):
        self.competition = identifier(competition)
        self.account_role = _account_role(account_role)
        self.account = identifier(account) if account is not None else None
        self.control_root = Path(control_root).resolve()
        self.delivery_root = Path(delivery_root).resolve()

    def _candidate(self, candidate_id: str) -> tuple[dict, Path]:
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
        filename = identifier(validation.get("artifact_filename"))
        artifact = (self.delivery_root / candidate_id / filename).resolve()
        if not artifact.is_relative_to(self.delivery_root / candidate_id) or not artifact.is_file():
            raise ValueError("Delivery artifact is missing from the Host staging directory")
        request = {"schema_version": 1, **identity, "artifact_sha256": validated_sha,
                   "artifact_filename": filename}
        kind = validation.get("artifact_type", "csv")
        if kind not in ("csv", "type_c"):
            raise ValueError("Expected a CSV or Type C artifact")
        if "artifact_type" in validation:
            request["artifact_type"] = kind
        if "targets" in validation:
            request["targets"] = _private_targets(validation["targets"])
        return request, artifact

    def _check_approval(self, request: dict, account: str | None, role: str) -> None:
        if role != "main":
            return
        binding = {key: request[key] for key in ("competition", "candidate_id", "artifact_sha256")}
        binding.update(account=account, account_role=role)
        if account is None:
            raise PermissionError("Main account submission requires a Host-bound account")
        try:
            approval = read_object(
                self.control_root / "approvals" / f"{request['candidate_id']}.json", "approval lock",
            )
        except ValueError:
            raise PermissionError("Main account submission requires a Host approval lock") from None
        if approval.get("approved") is not True or any(
            approval.get(key) != value for key, value in binding.items()
        ):
            raise PermissionError("Main account approval does not match the final account and artifact")

    @staticmethod
    def _check_digest(actual: str, expected: str) -> None:
        if actual != expected:
            raise PermissionError("Staged delivery bytes differ from the validated SHA-256")

    def _freeze(self, artifact: Path, request: dict, outbox: Path) -> Path:
        """Publish only a complete, digest-checked copy in the Host's private outbox."""
        digest = request["artifact_sha256"]
        directory = outbox / "frozen" / digest
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        target = directory / request["artifact_filename"]
        hasher = hashlib.sha256()
        fd, name = tempfile.mkstemp(prefix=".artifact-", dir=directory)
        temp = Path(name)
        try:
            with os.fdopen(fd, "wb") as output, artifact.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(block)
                    hasher.update(block)
                self._check_digest(hasher.hexdigest(), digest)
                output.flush()
                os.fchmod(output.fileno(), 0o400)
                os.fsync(output.fileno())
            os.replace(temp, target)
        except PermissionError:
            raise
        except OSError:
            raise ValueError("Unable to freeze the staged delivery artifact") from None
        finally:
            temp.unlink(missing_ok=True)
        return target

    def request_submission(self, candidate_id: str) -> dict:
        """Stage a structured request after all Host checks pass."""
        candidate_id = identifier(candidate_id)
        outbox = self.control_root / "submit" / candidate_id
        path = outbox / "SUBMIT_REQUEST.json"
        with locked(outbox / ".lock"):
            binding, artifact = self._candidate(candidate_id)
            self._check_approval(binding, self.account, self.account_role)
            try:
                with artifact.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
            except OSError:
                raise ValueError("Unable to read the staged delivery artifact") from None
            self._check_digest(digest, binding["artifact_sha256"])
            request = {**binding, "account_role": self.account_role}
            if path.is_file():
                if read_object(path, "submission request") != request:
                    raise PermissionError("Candidate already has a different submission request")
            else:
                write_object(path, request)
        return request

    def verify_staged_request(
        self, candidate_id: str, *, account: str, account_role: str, targets: dict | None = None,
    ) -> tuple[dict, Path]:
        """Verify the final Host account and freeze the exact bytes the platform will use."""
        candidate_id = identifier(candidate_id)
        account, role = identifier(account), _account_role(account_role)
        outbox = self.control_root / "submit" / candidate_id
        with locked(outbox / ".lock"):
            queued = read_object(outbox / "SUBMIT_REQUEST.json", "submission request")
            current, artifact = self._candidate(candidate_id)
            queued_role = _account_role(queued.get("account_role"))
            if queued != {**current, "account_role": queued_role}:
                raise PermissionError("Submission request differs from current Host validation")
            self._check_approval(current, account, role)
            resources = current.get("targets", {}) | (_private_targets(targets) if targets is not None else {})
            if current.get("artifact_type") == "type_c":
                ref = resources.get("notebook", {}).get("ref")
                if not isinstance(ref, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", ref):
                    raise ValueError("Type C delivery requires a private notebook reference")
            frozen = self._freeze(artifact, current, outbox)
        return {**current, "targets": resources, "account": account, "account_role": role}, frozen

    def consume_staged_request(
        self, candidate_id: str, *, account: str, account_role: str, platform, targets: dict | None = None,
        send_id: str | None = None, on_verified=None,
    ):
        """Call a trusted platform adapter already bound to the selected account."""
        request, frozen = self.verify_staged_request(
            candidate_id, account=account, account_role=account_role, targets=targets,
        )
        if send_id is not None:
            request['send_id'] = identifier(send_id)
        if on_verified is not None:
            on_verified(request)
        if request.get("artifact_type") == "type_c":
            result = platform.push_kernel(deepcopy(request), frozen)
            kernel = request["targets"]["notebook"]["ref"]
            version = result.get("kernel_version") if isinstance(result, dict) else None
            if type(version) is not int or version < 1 or result.get("kernel") != kernel:
                raise ValueError("Type C push did not return the expected kernel and version")
            request.update(kernel=kernel, kernel_version=version)
        # A Type C push can take time. Recheck the approval before charging the slot.
        self._check_approval(request, request["account"], request["account_role"])
        platform.consume_budget(deepcopy(request))
        return platform.submit(request, frozen)
