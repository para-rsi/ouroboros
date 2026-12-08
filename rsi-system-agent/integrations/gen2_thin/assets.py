"""Search the catalog and plan read-only bindings under the frozen competition policy."""

from hashlib import sha256
from pathlib import Path
import time

from ._host import identifier, locked, read_object, write_object

from .boundary import CATALOG


class Assets:
    def __init__(self, private, host, policy, catalog=CATALOG):
        self.host, self.policy, self.catalog = host, policy, catalog
        self.receipt = private / "ASSET_MOUNTS.json"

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

    def request(self, asset_id):
        rows = [row for row in self.rows() if row["id"] == asset_id]
        approved = self.policy.get("approved", {}).get(asset_id)
        if (len(rows) != 1 or not approved or asset_id in self.policy.get("denied", ())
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
        allowed = (Path("/mnt/data"), Path("/mnt/contest_ceph"), Path("/mnt/zt/disk4/approved-public-assets"))
        if (not any(path != root and path.is_relative_to(root) for root in allowed)
                or ".." in path.parts or row.get("complete") is not True):
            raise PermissionError("asset is outside approved public storage or incomplete")
        slot = "/assets/" + sha256(asset_id.encode()).hexdigest()[:20]
        with locked(self.receipt.with_suffix(".lock")):
            mounts = self.mounts()
            added = slot not in mounts
            if added:
                mounts[slot] = dict(path=str(path), asset_id=asset_id)
                write_object(self.receipt, mounts)
        return {"asset_id": asset_id, "path": slot, "state": "reattach_pending" if added else "approved"}

    def mounts(self):
        return read_object(self.receipt, "asset mounts") if self.receipt.is_file() else {}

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
        allowed = (Path("/mnt/data"), Path("/mnt/contest_ceph"), Path("/mnt/zt/disk4/approved-public-assets"))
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
            if any(path != root and path.is_relative_to(root) for root in allowed) and ".." not in path.parts:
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
