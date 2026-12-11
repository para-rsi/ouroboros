"""Search the catalog and deliver assets under the frozen competition policy."""

from hashlib import sha1, sha256
from pathlib import Path
import os
import shutil
from tempfile import TemporaryDirectory
from threading import Lock
import time

from ._host import identifier, locked, read_object, write_object

from .boundary import CATALOG

GIB = 1024**3
ASSET_REQUEST_SECONDS = 600
DEFAULT_REMOTE_CACHE_DIR = Path("/mnt/zt/disk4/public-asset-cache")
ASSET_LIMITS = dict(max_asset_bytes=64 * GIB, max_round_bytes=192 * GIB, max_companion_bytes=GIB)
PUBLIC_ROOTS = tuple(map(Path, ("/mnt/data", "/mnt/contest_ceph", "/mnt/zt/disk4/approved-public-assets")))


class AssetDeferred(ValueError):
    """The request can proceed if the missing evidence or resource becomes available."""


def _slot(asset_id):
    return sha256(asset_id.encode()).hexdigest()[:20]


def copy_asset_stream(reader, writer, evidence, checkpoint):
    size, digest = evidence["size"], evidence.get("digest")
    checksum = sha256()
    git_blob = sha1(f"blob {size}\0".encode(), usedforsecurity=False) if digest and len(digest) == 40 else None
    read = getattr(reader, "read1", reader.read)
    remaining = size
    while remaining:
        checkpoint()
        block = read(min(remaining, 4 * 1024**2))
        if not block:
            break
        if writer is not None:
            writer.write(block)
        checksum.update(block)
        if git_blob is not None:
            git_blob.update(block)
        remaining -= len(block)
    checkpoint()
    if remaining or reader.read(1) or (digest and (git_blob or checksum).hexdigest() != digest):
        raise PermissionError("asset_version_mismatch: content differs from verified release")
    return checksum.hexdigest()


def _copy_verified(source, destination, evidence, checkpoint):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, destination.open("xb") as writer:
        copy_asset_stream(reader, writer, evidence, checkpoint)
    destination.chmod(0o444)


class AssetDelivery:
    """One run writer reserves quotas and publishes prepared directories via rename."""

    def __init__(self, run, private, rules, deadline, *, clock=time.time, create=True):
        self.root = run / "_asset_delivery"
        self.visible = self.root / "visible"
        self.receipts = private / "asset-delivery"
        self.rules, self.deadline, self.clock = rules, deadline, clock
        self.lock, self.pending = Lock(), {}
        if create:
            self.visible.mkdir(mode=0o755, parents=True, exist_ok=True)
            self.root.chmod(0o755)
            self.visible.chmod(0o755)
            self.receipts.mkdir(mode=0o700, exist_ok=True)
            for leftover in self.root.glob(".staging-*"):
                shutil.rmtree(leftover)

    def ready(self, asset_id):
        slot = _slot(asset_id)
        receipt = self.receipts / f"{slot}.json"
        if (self.visible / slot).is_dir() and receipt.is_file():
            row = read_object(receipt, "ready asset receipt")
            if row["asset_id"] == asset_id:
                return row
        return None

    def ready_assets(self):
        if not self.visible.is_dir():
            return []
        return [read_object(self.receipts / f"{slot.name}.json", "ready asset receipt")
                for slot in self.visible.iterdir() if slot.is_dir()]

    def replay(self, asset_id, source, kaggle_ref, verify, *, deadline=None):
        stop = deadline if deadline is not None else min(self.deadline, self.clock() + ASSET_REQUEST_SECONDS)
        with self.lock:
            ready = self.ready(asset_id)
            if ready is None:
                return None
            if source is not None and source != ready["source"]:
                raise PermissionError("asset_version_mismatch: this ID already has a different release")
            if kaggle_ref is None or ready["kaggle_route"] != "local_only":
                if kaggle_ref is not None and kaggle_ref not in (ready.get("requested_kaggle_ref"), ready.get("kaggle_ref")):
                    raise PermissionError("asset_version_mismatch: this ID already has a different route")
                return self._view(ready)
            if self.clock() >= stop:
                return self._view(ready)
            if asset_id in self.pending:
                raise AssetDeferred("asset_request_pending: retry after the current asset request finishes")
            self.pending[asset_id] = (ready["kind"], 0)

        slot = _slot(asset_id)
        try:
            route = verify.retry_native(self.visible / slot, ready, kaggle_ref, deadline=stop)
            if route:
                with self.lock:
                    if self.clock() < stop:
                        ready.update(route, requested_kaggle_ref=kaggle_ref)
                        ready.pop("kaggle_reason", None)
                        write_object(self.receipts / f"{slot}.json", ready)
            return self._view(ready)
        finally:
            with self.lock:
                self.pending.pop(asset_id)

    def publish(self, asset_id, row, path, verify, *, source=None, kaggle_ref=None):
        stop = min(self.deadline, self.clock() + ASSET_REQUEST_SECONDS)

        def checkpoint():
            if self.clock() >= stop:
                raise AssetDeferred("asset_request_deadline: verification or copy exceeded its time window")

        checkpoint()
        with self.lock:
            ready = self.ready(asset_id)
            if ready is None:
                if asset_id in self.pending:
                    raise AssetDeferred("asset_request_pending: retry this request after its current copy finishes")
                self.pending[asset_id] = (row.get("kind"), 0)
        if ready is not None:
            return self.replay(asset_id, source, kaggle_ref, verify, deadline=stop)

        slot = _slot(asset_id)
        target = self.visible / slot
        receipt_path = self.receipts / f"{slot}.json"
        try:
            if path is None:
                plan = verify.plan_remote(asset_id, row["kind"], source=source, kaggle_ref=kaggle_ref, deadline=stop)
            else:
                plan = verify.plan(asset_id, row, path, source=source, kaggle_ref=kaggle_ref, deadline=stop)
            kind, files = plan["kind"], plan["files"]
            limits = self.rules["classes"][kind]
            size = sum(file["size"] for file in files.values())
            with self.lock:
                checkpoint()
                ready = self.ready_assets()
                reserved = sum(byte_count for _, byte_count in self.pending.values())
                asset_limit = min(limits["max_asset_bytes"], ASSET_LIMITS["max_asset_bytes"]) if path is None else limits["max_asset_bytes"]
                round_limit = min(self.rules["max_round_bytes"], ASSET_LIMITS["max_round_bytes"]) if path is None else self.rules["max_round_bytes"]
                if size > asset_limit:
                    raise PermissionError("asset_quota_exceeded: single asset")
                if size + reserved + sum(item["size_bytes"] for item in ready) > round_limit:
                    raise PermissionError("asset_quota_exceeded: round total")
                used_by_class = sum(item["size_bytes"] for item in ready if item["kind"] == kind)
                reserved_by_class = sum(bytes_used for other_kind, bytes_used in self.pending.values() if other_kind == kind)
                if size + reserved_by_class + used_by_class > limits["max_round_bytes"]:
                    raise PermissionError("asset_quota_exceeded: round class total")
                if size + reserved > shutil.disk_usage(self.root).free:
                    raise PermissionError("asset_quota_exceeded: shared disk space")
                self.pending[asset_id] = (kind, size)
            remote = path is None
            if remote:
                path = verify.materialize(plan, slot, deadline=stop, checkpoint=checkpoint)
                checkpoint()
            with TemporaryDirectory(prefix=".staging-", dir=self.root) as scratch:
                staged = Path(scratch) / slot
                staged.mkdir(mode=0o755)
                for relative, evidence in files.items():
                    original, destination = (path / relative if path.is_dir() else path), staged / relative
                    if remote and original.stat().st_dev == staged.stat().st_dev:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        os.link(original, destination)
                    else:
                        _copy_verified(original, destination, evidence, checkpoint)
                route = verify.check(staged, plan, deadline=stop)
                result = dict(asset_id=asset_id, state="ready", path=f"/assets/{slot}", kind=kind,
                              version=plan["version"], license=plan["license"], source=plan["source"],
                              size_bytes=size, files=files, requested_kaggle_ref=kaggle_ref,
                              attested_kaggle_ref=plan.get("attested_kaggle_ref"), **route)
                with self.lock:
                    checkpoint()
                    write_object(receipt_path, result)
                    directories = [directory for directory in staged.rglob("*") if directory.is_dir()]
                    try:
                        for directory in directories:
                            directory.chmod(0o555)
                        staged.rename(target)
                        # A cross-directory rename needs write access to change the slot's parent.
                        # The entire visible tree is already mounted read-only in the containers.
                        target.chmod(0o555)
                    except OSError:
                        if target.is_dir():
                            target.rename(staged)
                        for directory in directories:
                            directory.chmod(0o755)
                        raise
            return self._view(result)
        finally:
            with self.lock:
                if not target.is_dir():
                    receipt_path.unlink(missing_ok=True)
                self.pending.pop(asset_id)

    @staticmethod
    def _view(row):
        return {key: value for key, value in row.items()
                if key not in ("files", "requested_kaggle_ref", "attested_kaggle_ref", "kind", "kaggle_account")}


class Assets:
    def __init__(self, private, host, policy, catalog=CATALOG, *, enabled=True, delivery=None, verifier=None):
        self.host, self.policy, self.catalog = host, policy, catalog
        self.receipt = private / "ASSET_MOUNTS.json"
        self.enabled, self.delivery, self.verifier = enabled, delivery, verifier

    @property
    def visible(self):
        return self.delivery.visible if self.enabled and self.delivery else None

    def shared_mount(self, worker):
        path = self.visible
        if (worker.read(("test", "-d", str(path)), timeout=8).returncode
                or worker.read(("test", "-r", str(path)), timeout=8).returncode
                or worker.read(("test", "-x", str(path)), timeout=8).returncode):
            raise ValueError("shared asset delivery slot is unreadable on the worker")
        return {"/assets": path}

    def rows(self):
        catalog = read_object(self.catalog, "asset catalog")
        return catalog["models"] + catalog["datasets"]

    def search(self, query):
        if not isinstance(query, str):
            raise ValueError("asset search requires text")
        terms = query.casefold().split()
        rows = [row for row in self.rows() if all(word in
                f"{row['name']} {row['id']} {row.get('format', '')}".casefold() for word in terms)]
        matches = [{key: row.get(key) for key in ("id", "name", "kind", "complete", "format", "size_bytes")}
                   for row in rows[:20]]
        return {"matches": len(rows), "results": matches}

    def request(self, asset_id, *, source=None, kaggle_ref=None, kind=None):
        if not self.enabled:
            raise PermissionError("asset requests are disabled for this run")
        if not isinstance(asset_id, str) or not asset_id or len(asset_id) > 512:
            raise ValueError("asset request requires a catalog ID")
        if asset_id in self.policy.get("denied", ()):
            raise PermissionError("asset explicitly denied by the task policy")
        if self.delivery is not None:
            if ready := self.delivery.replay(asset_id, source, kaggle_ref, self.verifier):
                return ready
        rows = [row for row in self.rows() if row["id"] == asset_id]
        if self.delivery is not None:
            if len(rows) > 1:
                raise PermissionError("asset inventory is ambiguous")
            row = rows[0] if rows else {}
            if kind is not None and (kind not in {"model", "dataset"} or (row and kind != row["kind"])):
                raise ValueError("asset kind differs from the catalog or is unsupported")
            local = row.get("host_paths", {}).get("gpu16")
            if not local and row.get("host") == "gpu16":
                local = row.get("asset_path")
            path = Path(local) if local else None
            if path is None or (not path.exists() and not path.is_symlink()):
                if not self.delivery.rules.get("allow_remote_fetch") or not source:
                    raise AssetDeferred("asset_not_local: supply a fixed public source with remote fetch enabled")
                row = {"kind": kind or row.get("kind")}
                path = None
            elif row.get("complete") is False:
                raise PermissionError("asset inventory is incomplete")
            return self.delivery.publish(asset_id, row, path, self.verifier, source=source, kaggle_ref=kaggle_ref)
        if source is not None or kaggle_ref is not None or kind is not None:
            raise PermissionError("automatic asset requests are disabled for this run")
        approved = self.policy.get("approved", {}).get(asset_id)
        if (len(rows) != 1 or not approved
                or approved.get("league_eligible") is not True or not approved.get("provenance")
                or approved.get("license") not in self.policy.get("licenses", ())
                or approved.get("license") in self.policy.get("denied_licenses", ())):
            raise PermissionError("asset lacks frozen license and leakage approval")
        row = rows[0]
        source = row.get("host_paths", {}).get(self.host)
        if not source and row.get("host") == self.host:
            source = row.get("asset_path")
        if not source or source != approved.get("paths", {}).get(self.host):
            raise PermissionError("asset version or worker path differs from the frozen approval")
        path = Path(source)
        if (not any(path != root and path.is_relative_to(root) for root in PUBLIC_ROOTS)
                or ".." in path.parts or row.get("complete") is not True):
            raise PermissionError("asset is outside approved public storage or incomplete")
        slot = "/assets/" + _slot(asset_id)
        with locked(self.receipt.with_suffix(".lock")):
            mounts = self.mounts()
            added = slot not in mounts
            if added:
                mounts[slot] = dict(path=str(path), asset_id=asset_id)
                write_object(self.receipt, mounts)
        return {"asset_id": asset_id, "path": slot, "state": "reattach_pending" if added else "approved"}

    def mounts(self):
        return read_object(self.receipt, "asset mounts") if self.enabled and not self.delivery and self.receipt.is_file() else {}

    def resolve_for_host(self, target_host: str) -> dict[str, Path]:
        """Resolve approved mounted assets strictly under target_host's frozen policy binding."""
        current = self.mounts()
        if not current:
            return {}
        if target_host == self.host:
            return {slot: Path(row["path"]) for slot, row in current.items() if isinstance(row, dict) and row.get("path")}
        try:
            catalog_by_id = {row["id"]: row for row in self.rows() if isinstance(row, dict) and row.get("id")}
        except (OSError, ValueError):
            return {}
        resolved: dict[str, Path] = {}
        for slot, row in current.items():
            aid = row.get("asset_id") if isinstance(row, dict) else None
            if not aid or aid in self.policy.get("denied", ()):
                continue
            approved = self.policy.get("approved", {}).get(aid)
            cat_row = catalog_by_id.get(aid)
            if not approved or not cat_row or cat_row.get("complete") is not True:
                continue
            src = cat_row.get("host_paths", {}).get(target_host)
            if not src and cat_row.get("host") == target_host:
                src = cat_row.get("asset_path")
            if not src or src != approved.get("paths", {}).get(target_host):
                continue
            path = Path(src)
            if any(path != root and path.is_relative_to(root) for root in PUBLIC_ROOTS) and ".." not in path.parts:
                resolved[slot] = path
        return resolved


def record_public_asset(directory, *, name, kind, source, license_id, path):
    """Write a local intake receipt that the catalog owner can review after a run."""
    if kind not in ("model", "dataset") or not source.startswith("https://") or not license_id.strip():
        raise ValueError("catalog intake requires a public release URL and license")
    path = Path(path).resolve(strict=True)
    job = identifier(name)
    queue = Path(directory) / f"{job}.json"
    with locked(queue.with_suffix(".lock")):
        if queue.exists():
            raise ValueError("catalog intake name already recorded")
        write_object(queue, {"name": name, "kind": kind, "source": source, "license": license_id,
                             "asset_path": str(path), "recorded_at": time.time(), "status": "pending_catalog_review"})
    return queue
