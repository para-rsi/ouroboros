"""Project live Host snapshots and stage requests for verified delivery bytes."""

from copy import deepcopy
from dataclasses import dataclass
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
from .submission_progress import SubmissionProgress

_PACKAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_VERSION = re.compile(r"(?:[~<>=!]{0,2}[0-9][0-9A-Za-z.*!+_-]{0,23})(?:,\s*[~<>=!]{0,2}[0-9][0-9A-Za-z.*!+_-]{0,23})*")
_GPU = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .+_-]{0,39}")


def _account_role(value: str) -> str:
    if value not in ("main", "test"):
        raise ValueError("Expected a Host-bound main or test account role")
    return value


def _account_name(value: str) -> str:
    return identifier(value.strip().casefold() if isinstance(value, str) else value)


@dataclass(frozen=True, init=False)
class AccountAuthority:
    """Host registry of platform accounts and the credential selectors bound to them."""
    account_roles: tuple[tuple[str, str], ...]
    credential_accounts: tuple[tuple[str, str], ...]

    def __init__(self, account_roles, credential_accounts):
        roles = {_account_name(account): _account_role(role) for account, role in account_roles.items()}
        credentials = {_account_name(ref): _account_name(account) for ref, account in credential_accounts.items()}
        if (not roles or len(roles) != len(account_roles) or len(credentials) != len(credential_accounts)
                or set(credentials.values()) != roles.keys()):
            raise ValueError('Each Host account needs an unambiguous role and credential binding')
        object.__setattr__(self, 'account_roles', tuple(sorted(roles.items())))
        object.__setattr__(self, 'credential_accounts', tuple(sorted(credentials.items())))

    def role(self, account):
        try:
            return dict(self.account_roles)[_account_name(account)]
        except (ValueError, KeyError):
            raise PermissionError('Platform account is absent from the Host registry') from None

    def verify_credential(self, account, credential_ref):
        try:
            ref = _account_name(credential_ref)
            credential_account = dict(self.credential_accounts)[ref]
        except (ValueError, KeyError):
            raise PermissionError('Platform credential is absent from the Host registry') from None
        if credential_account != account:
            raise PermissionError('Platform credential belongs to a different Host account')
        return ref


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
        self, *, competition: str, account: str, authority: AccountAuthority, target_path: Path,
        quota_path: Path, mid_ledger_path: Path | None = None,
    ):
        self.competition = identifier(competition)
        self.authority = authority
        self.account_role = authority.role(account)
        self.account = _account_name(account)
        self.target_path = Path(target_path)
        self.quota_path = Path(quota_path)
        self.mid_ledger_path = Path(mid_ledger_path) if mid_ledger_path is not None else None

    def _run_in_flight(self, account) -> int:
        ledger = read_object(self.mid_ledger_path, "MID ledger")
        items = ledger.get("items")
        if ledger.get("competition") != self.competition or not isinstance(items, dict):
            raise ValueError("MID ledger does not match the Host competition")
        references = set()
        for item_id, item in items.items():
            if (isinstance(item, dict) and item.get("phase") == "score_wait"
                    and isinstance(item.get("account_name"), str)
                    and item["account_name"].strip().casefold() == account):
                ref = item.get("submission_ref")
                references.add(("ref", str(ref)) if type(ref) in (int, str) and ref else ("item", item_id))
        return len(references)

    def read(self, *, now: float | None = None, account: str | None = None) -> dict:
        """Return the approved environment and UTC daily quota for one account."""
        now = time.time() if now is None else now
        name = self.account if account is None else _account_name(account)
        role = self.authority.role(name)
        today = datetime.fromtimestamp(now, timezone.utc).date()
        target_snapshot = read_object(self.target_path, "target environment")
        if target_snapshot.get("competition", self.competition) != self.competition:
            raise ValueError("Target environment does not match the Host competition")
        target = _target_view(target_snapshot)
        snapshot = read_object(self.quota_path, "public quota snapshot")
        if snapshot.get("competition") != self.competition:
            raise ValueError("Quota snapshot does not match the Host competition")
        available = (snapshot.get("status", "ready") == "ready" and not snapshot.get("quota_unavailable")
                     and snapshot.get("source") not in ("fixed_daily_limit", "config_fallback"))
        account = {}
        if available and snapshot.get("pool_mode") is True:
            pool = snapshot.get("pool_accounts")
            if not isinstance(pool, list):
                raise ValueError("Invalid account pool in Host quota snapshot")
            rows = [row for row in pool if isinstance(row, dict) and isinstance(row.get("name"), str)
                    and row["name"].strip().casefold() == name]
            if len(rows) != 1:
                raise ValueError("Expected one quota entry for the Host account")
            account = rows[0]
        elif available:
            if _account_name(snapshot.get("account_name") or snapshot.get("selected_account")) != name:
                raise ValueError("Quota snapshot does not match the Host account")
            account = snapshot

        checked = snapshot.get("checked_epoch")
        age = now - checked if type(checked) in (int, float) and math.isfinite(checked) and 0 < checked <= now else None
        fresh = age is not None and age <= 86400 and datetime.fromtimestamp(checked, timezone.utc).date() == today
        available = available and account.get("eligible") is not False
        status = "unavailable" if not available else ("current" if fresh else "stale")
        quota = {"date_utc": today.isoformat(), "status": status,
                 "used_today": None, "remaining_today": None,
                 "in_flight": None, "in_flight_scope": None,
                 "checked_epoch": checked if type(checked) in (int, float) and math.isfinite(checked) else None,
                 "age_seconds": age}
        if available and fresh:
            quota["used_today"] = _count(account.get("used_today"), "used")
            quota["remaining_today"] = _count(account.get("remaining_today"), "remaining")
        if available and fresh and account.get("in_flight") is not None:
            quota.update(in_flight=_count(account["in_flight"], "in-flight"), in_flight_scope="account")
        elif self.mid_ledger_path is not None:
            quota.update(in_flight=self._run_in_flight(name), in_flight_scope="run")
        return {"competition": self.competition, "account_role": role,
                "target": target, "quota": quota}


def _private_targets(value: object) -> dict:
    if not isinstance(value, dict) or value.keys() - {"notebook", "dataset", "model"}:
        raise ValueError("Expected Host notebook, dataset, or model target metadata")
    if any(not isinstance(target, dict) or target.get("is_private") is not True
           for target in value.values()):
        raise PermissionError("Every declared upload target must have boolean is_private=true")
    return deepcopy(value)


def submission_kind(value):
    if value not in ('mid', 'final'):
        raise ValueError('Submission kind must be mid or final')
    return value


class SubmissionGate:
    """Spool requests and hand frozen bytes to the final Host platform account."""

    def __init__(
        self, *, competition: str, account: str, authority: AccountAuthority, control_root: Path, delivery_root: Path,
    ):
        self.competition = identifier(competition)
        self.account_role = authority.role(account)
        self.account = _account_name(account)
        self.authority = authority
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

    def _outbox(self, candidate_id, kind):
        root = self.control_root / "submit" / candidate_id
        return root / "mid" if submission_kind(kind) == "mid" else root

    def _check_approval(self, request: dict, *, account: str, credential_ref: str) -> str:
        role = self.authority.role(account)
        # Resolve the actual credential binding even for test accounts.
        self.authority.verify_credential(account, credential_ref)
        self._check_main_approval(request, account, role)
        return role

    def _check_main_approval(self, request: dict, account: str, role: str) -> None:
        if role != "main":
            return
        binding = {key: request[key] for key in ("competition", "candidate_id", "artifact_sha256")}
        binding.update(account_role=role)
        kind = request.get("submission_kind", "final")
        name = request['candidate_id']
        if kind == "mid":
            name += ".mid"
            binding["submission_kind"] = "mid"
        try:
            approval = read_object(self.control_root / "approvals" / f"{name}.json", "approval lock")
        except ValueError:
            raise PermissionError("Main account submission requires a Host approval lock") from None
        approval_account = approval.get("account")
        if (not isinstance(approval_account, str) or approval_account.strip().casefold() != account
            or approval.get("submission_kind", "final") != kind or approval.get("approved") is not True or any(
            approval.get(key) != value for key, value in binding.items()
        )):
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

    def request_submission(self, candidate_id: str, *, submission_kind: str = 'final') -> dict:
        """Stage a structured request after all Host checks pass."""
        candidate_id = identifier(candidate_id)
        outbox = self._outbox(candidate_id, submission_kind)
        path = outbox / "SUBMIT_REQUEST.json"
        with locked(outbox / ".lock"):
            binding, artifact = self._candidate(candidate_id)
            if submission_kind == 'mid':
                binding['submission_kind'] = 'mid'
            self._check_main_approval(binding, self.account, self.account_role)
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
        self, candidate_id: str, *, account: str, credential_ref: str, targets: dict | None = None,
        submission_kind: str = 'final',
    ) -> tuple[dict, Path]:
        """Verify the final Host account and freeze the exact bytes the platform will use."""
        candidate_id = identifier(candidate_id)
        self.authority.role(account)
        account = _account_name(account)
        outbox = self._outbox(candidate_id, submission_kind)
        with locked(outbox / ".lock"):
            queued = read_object(outbox / "SUBMIT_REQUEST.json", "submission request")
            current, artifact = self._candidate(candidate_id)
            if submission_kind == 'mid':
                current['submission_kind'] = 'mid'
            if queued != {**current, "account_role": self.account_role}:
                raise PermissionError("Submission request differs from current Host validation")
            role = self._check_approval(current, account=account, credential_ref=credential_ref)
            resources = current.get("targets", {}) | (_private_targets(targets) if targets is not None else {})
            if current.get("artifact_type") == "type_c":
                ref = resources.get("notebook", {}).get("ref")
                if not isinstance(ref, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", ref):
                    raise ValueError("Type C delivery requires a private notebook reference")
            frozen = self._freeze(artifact, current, outbox)
        return {**current, "targets": resources, "account": account, "account_role": role,
                "credential_ref": _account_name(credential_ref)}, frozen

    def consume_staged_request(
        self, candidate_id: str, *, platform, send_id: str, targets: dict | None = None,
        submission_kind: str = 'final', check_quota=None, reserve_final: int = 1, on_verified=None,
        release_if_absent=False, before_action=None,
    ):
        """The trusted adapter reconciles ambiguous operations by send ID and enforces quota atomically."""
        outbox = self._outbox(identifier(candidate_id), submission_kind)
        send_id = identifier(send_id)
        if submission_kind == 'mid' and (not callable(check_quota) or reserve_final < 1):
            raise ValueError('MID requires a stable send ID, live quota and a final reservation')
        with locked(outbox / '.send.lock'):
            request, frozen = self.verify_staged_request(
                candidate_id, account=getattr(platform, 'account', None),
                credential_ref=getattr(platform, 'credential_ref', None), targets=targets,
                submission_kind=submission_kind,
            )
            request['submission_kind'] = submission_kind

            def authority():
                if before_action is not None:
                    before_action()
                if (_account_name(getattr(platform, 'account', None)) != request['account']
                        or _account_name(getattr(platform, 'credential_ref', None)) != request['credential_ref']):
                    raise PermissionError('Platform account or credential binding changed during handoff')
                self._check_approval(request, account=request['account'], credential_ref=request['credential_ref'])

            kernel = request['targets'].get('notebook', {}).get('ref')

            def version(result):
                value = result.get('kernel_version') if isinstance(result, dict) else None
                if type(value) is not int or value < 1 or result.get('kernel') != kernel:
                    raise ValueError('Type C push did not return the expected kernel and version')
                return value

            request.update(send_id=send_id, reserve_final=reserve_final if submission_kind == 'mid' else 0)
            binding = {key: request[key] for key in ('account', 'account_role', 'credential_ref', 'artifact_sha256',
                                                     'targets', 'submission_kind')}
            progress = SubmissionProgress(outbox / f'{send_id}.json', binding)
            if release_if_absent:
                progress.release(platform, request)
                return {'status': 'released', 'send_id': send_id}
            if on_verified is not None:
                on_verified(request)
            def require_quota():
                authority()
                if check_quota is not None:
                    check_quota(request)

            if request.get('artifact_type') == 'type_c':
                pushed = progress.phase('pushed_version', platform, request,
                                        lambda: platform.push_kernel(deepcopy(request), frozen), version,
                                        before=require_quota)
                request.update(kernel=kernel, kernel_version=pushed)

            def consume():
                result = platform.consume_budget(deepcopy(request))
                return True if result is None else result

            progress.phase('quota_consumed', platform, request, consume, _quota_ack, before=require_quota)

            def submission(result):
                ref = result.get('receipt_ref') if isinstance(result, dict) else None
                if result is None or not isinstance(ref, str) or not ref.strip() or result.get('send_id') != send_id:
                    raise ValueError('Platform receipt must confirm this Host send')
                return ref

            receipt = progress.phase('platform_submission_id', platform, request,
                                     lambda: platform.submit(deepcopy(request), frozen), submission, before=authority)
            return {'send_id': send_id, 'receipt_ref': receipt}


def _quota_ack(result):
    if result is not True:
        raise ValueError('Platform must confirm quota consumption')
    return result
