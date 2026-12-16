"""In-run self-service public asset discovery, quota limits (64GiB/192GiB/1GiB), and delivery."""
from contextlib import suppress
from hashlib import sha1, sha256
import os, shutil, tempfile, time
from pathlib import Path
from ._contracts import artifact_items, copy_artifact
from ._host import identifier, locked, read_json_safe, utc_iso, write_object
from .boundary import CATALOG, DISK4

DEFAULT_REMOTE_CACHE_DIR = DISK4 / "public-asset-cache"
GIB, ASSET_REQUEST_SECONDS = 1024**3, 900.0
ASSET_LIMITS = {"max_asset_bytes": 64 * GIB, "max_round_bytes": 192 * GIB, "max_companion_bytes": 1 * GIB}
PUBLIC_ROOTS = tuple(dict.fromkeys((Path("/mnt/data"), Path("/mnt/contest_ceph"), DISK4 / "approved-public-assets", DISK4 / "public-assets", DEFAULT_REMOTE_CACHE_DIR, CATALOG.parent)))
_VIEW_HIDDEN = frozenset({"host_path", "files", "requested_kaggle_ref", "attested_kaggle_ref", "kaggle_account"})
class AssetDeferred(RuntimeError):
    pass
def _validate_asset_id(asset_id: str) -> str:
    if not isinstance(asset_id, str) or not (raw := asset_id.strip()):
        raise ValueError("asset_id is required")
    if (p := Path(raw)).is_absolute() or ".." in p.parts or "\\" in raw or "\x00" in raw or raw.startswith(("/", ".")):
        raise PermissionError(f"invalid asset_id (path escape forbidden): {asset_id!r}")
    return raw
def _slot(asset_id: str) -> str:
    raw = _validate_asset_id(asset_id)
    cand = raw.replace("/", "_").replace(":", "_")
    try:
        return identifier(cand, "asset_id")
    except ValueError:
        return sha256(raw.encode("utf-8")).hexdigest()[:20]
def copy_asset_stream(reader, writer, evidence=None, checkpoint=None) -> str:
    size, digest = (evidence["size"] if isinstance(evidence, dict) and "size" in evidence else None), (evidence.get("digest") if isinstance(evidence, dict) else None)
    checksum, git_blob = sha256(), (sha1(f"blob {size}\0".encode(), usedforsecurity=False) if size is not None and digest and len(digest) == 40 else None)
    read, remaining = getattr(reader, "read1", reader.read), size
    while remaining is None or remaining:
        checkpoint and checkpoint()
        if not (block := read(1 << 20 if remaining is None else min(remaining, 4 * 1024**2))):
            break
        writer is not None and writer.write(block)
        checksum.update(block)
        git_blob is not None and git_blob.update(block)
        if remaining is not None:
            remaining -= len(block)
    checkpoint and checkpoint()
    if (remaining is not None and (remaining or reader.read(1))) or (digest and (git_blob or checksum).hexdigest() != digest):
        raise PermissionError("asset_version_mismatch: content differs from verified release")
    return checksum.hexdigest()
def _copy_verified(src: Path, dst: Path, evidence, checkpoint) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as reader, dst.open("xb") as writer:
        h = copy_asset_stream(reader, writer, evidence, checkpoint)
    dst.chmod(0o444)
    return h
def record_public_asset(directory, *, name, kind, source, license_id, path) -> dict:
    mp = Path(directory) / "PUBLIC_ASSETS.json"
    doc = read_json_safe(mp, {"assets": []})
    entry = {"name": name, "kind": kind, "source": source, "license_id": license_id, "path": str(path), "recorded_at": utc_iso()}
    doc["assets"] = [a for a in doc.get("assets", []) if a.get("name") != name] + [entry]
    write_object(mp, doc, mode=0o644)
    return entry
class AssetDelivery:
    def __init__(self, run, private, rules, deadline, *, clock=time.time, create=True):
        self.run, self.private, self.rules, self.deadline, self.clock = Path(run), Path(private), rules or {}, float(deadline), clock
        self.root = self.run / "_asset_delivery"
        self.visible = self.dir = self.root / "visible"
        self.receipts, self.manifest = self.private / "asset-delivery", self.private / "ASSET_DELIVERY.json"
        if create:
            self.visible.mkdir(mode=0o755, parents=True, exist_ok=True)
            with suppress(OSError):
                self.root.chmod(0o755)
                self.visible.chmod(0o755)
            self.receipts.mkdir(mode=0o700, parents=True, exist_ok=True)
            for leftover in self.root.glob(".staging-*"):
                shutil.rmtree(leftover, ignore_errors=True)
    @staticmethod
    def _view(rec: dict) -> dict:
        return {k: v for k, v in rec.items() if k not in _VIEW_HIDDEN}
    def ready_assets(self) -> dict:
        doc = read_json_safe(self.manifest, {})
        raw = dict(doc.get("ready", {})) if isinstance(doc, dict) and isinstance(doc.get("ready"), dict) else {}
        out = {}
        for aid, rec in raw.items():
            if not isinstance(rec, dict):
                continue
            hp = rec.get("host_path") or rec.get("path")
            if hp and Path(hp).exists():
                out[aid] = rec
        return out
    ready = lambda self, asset_id: self.ready_assets().get(str(asset_id))
    def for_staging(self) -> dict:
        verified = {}
        for aid, rec in self.ready_assets().items():
            if not isinstance(rec, dict) or not rec.get("verified") or rec.get("kaggle_route") != "companion":
                continue
            hp = rec.get("host_path") or rec.get("path")
            slot = str(rec.get("slot") or _slot(aid))
            if hp and Path(slot).name == slot and slot not in (".", ".."):
                verified[slot] = hp
        return {"verified_originals": verified}
    def publish(self, asset_id, row, path, verify=None, *, source=None, requested_source=None, kaggle_ref=None, extra=None) -> dict:
        if not (verified := bool(verify(path)) if callable(verify) else True):
            raise PermissionError(f"asset verification failed: {asset_id}")
        slot = (row or {}).get("slot") or _slot(asset_id)
        host_p = str(path)
        container_p = (row or {}).get("path") if str((row or {}).get("path") or "").startswith("/assets/") else host_p
        rec = {**(row or {}), "asset_id": str(asset_id), "slot": slot, "state": "ready", "path": container_p, "host_path": host_p, "source": source or (row or {}).get("source"), **({"requested_source": requested_source} if requested_source else {}), "kaggle_ref": kaggle_ref, "requested_kaggle_ref": kaggle_ref, "verified": verified, "published_at": utc_iso(self.clock()), **(extra or {})}
        cur = read_json_safe(self.manifest, {"ready": {}})
        cur.setdefault("ready", {})[str(asset_id)] = rec
        write_object(self.manifest, cur)
        with suppress(OSError):
            self.receipts.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_object(self.receipts / f"{slot}.json", rec)
        return self._view(rec)
    def replay(self, asset_id, source, kaggle_ref, verify=None, *, deadline=None) -> dict | None:
        hit = self.ready(asset_id)
        if hit is None:
            return None
        accepted = {s for s in (hit.get("source"), hit.get("requested_source")) if s}
        if source is not None and accepted and source not in accepted:
            raise PermissionError("asset_version_mismatch: this ID already has a different release")
        if kaggle_ref is not None and hit.get("kaggle_route") != "local_only" and kaggle_ref not in (hit.get("requested_kaggle_ref"), hit.get("kaggle_ref")):
            raise PermissionError("asset_version_mismatch: this ID already has a different route")
        return {"ok": True, **self._view(hit), "state": "ready"}
class Assets:
    def __init__(self, private, host, policy, catalog=CATALOG, *, enabled=True, delivery=None, verifier=None):
        self.private, self.host, self.policy = Path(private), host, (dict(policy) if isinstance(policy, dict) else {})
        self.catalog, self.enabled, self.delivery, self.verifier = Path(catalog), bool(enabled), delivery, verifier
        self.manifest_path, self.lock_path, self.stage_dir = self.private / "ASSETS.json", self.private / ".assets.lock", self.private / "staged-assets"
    rows = lambda self: list(doc.get("assets", [])) if isinstance(doc := read_json_safe(self.manifest_path, {}), dict) else []
    visible = lambda self: [r for r in self.rows() if (p := r.get("host_path") or r.get("path")) and Path(p).exists()]
    shared_mount = lambda self, worker=None: ({"/assets": self.delivery.visible} if self.enabled and self.delivery is not None else self.stage_dir)
    def mounts(self):
        if not self.enabled:
            return []
        if self.delivery is not None:
            return [(str(self.delivery.visible), "/assets")]
        return [(r["path"], f"/inputs/assets/{r['slot']}") for r in self.visible() if r.get("slot")]
    resolve_for_host = lambda self, target_host="": self.mounts()
    def _catalog_entries(self) -> list[tuple[str, dict]]:
        if not self.catalog.is_file():
            return []
        doc = read_json_safe(self.catalog, {})
        if not isinstance(doc, dict):
            return []
        return [(sec_kind, row) for sec, sec_kind in (("models", "model"), ("datasets", "dataset")) for row in (doc.get(sec) or ()) if isinstance(row, dict)]
    def _remote_search_enabled(self) -> bool:
        return bool(self.enabled and self.delivery is not None and self.delivery.rules.get("allow_remote_fetch") and self.verifier is not None and hasattr(self.verifier, "search_hf"))
    def search(self, query="", *, remote=None, kind=None, limit=10) -> dict:
        if not isinstance(query, str):
            raise ValueError("asset search requires text")
        rem = (str(remote).strip().lower() if remote is not None else "") or "local"
        if rem not in ("local", "hf"):
            raise ValueError("remote must be 'local' or 'hf'")
        if kind is not None and kind not in ("model", "dataset"):
            raise ValueError("kind must be 'model' or 'dataset'")
        if rem == "hf":
            if not self._remote_search_enabled():
                raise PermissionError("remote_asset_search_disabled")
            return self.verifier.search_hf(query, kind=kind or "model", limit=limit)
        cap = max(1, min(50, int(20 if limit is None else limit)))
        terms = query.casefold().split()
        if self.catalog.is_file():
            matched = []
            for sec_kind, row in self._catalog_entries():
                rkind = str(row.get("kind") or sec_kind)
                if kind is not None and rkind != kind:
                    continue
                fmt = row.get("format")
                fmt_txt = " ".join(str(x) for x in fmt) if isinstance(fmt, list) else str(fmt or "")
                topics = " ".join(str(t) for t in row.get("topics") or ()) if isinstance(row.get("topics"), list) else ""
                repo = row.get("repo") or row.get("source_model") or ""
                prov = row.get("provenance") or ""
                hay = f"{row.get('id') or ''} {row.get('name') or ''} {repo} {prov} {row.get('relative_path') or ''} {fmt_txt} {topics}".casefold()
                if all(t in hay for t in terms):
                    aid = row.get("id") or row.get("name")
                    matched.append({"id": aid, "asset_id": aid, "name": row.get("name"), "kind": rkind, "complete": row.get("complete"), "format": fmt, "size_bytes": row.get("size_bytes"), **({"repo": repo} if repo else {}), **({"provenance": prov} if prov else {})})
            total, results = len(matched), matched[:cap]
        elif self.catalog.is_dir():
            items = [{"asset_id": p.name, "id": p.name, "name": p.name, "path": str(p), "is_dir": p.is_dir()} for p in sorted(self.catalog.iterdir()) if all(t in p.name.casefold() for t in terms)]
            total, results = len(items), items[:cap]
        else:
            total, results = 0, []
        extra = {"remote_search_available": True} if (total == 0 and self._remote_search_enabled()) else {}
        return {"ok": True, "source": "local", "query": query, "matches": total, "results": results, **extra}
    def _check_policy(self, asset_id: str) -> None:
        if any(k in self.policy for k in ("approved", "licenses", "denied_licenses")):
            ap = (self.policy.get("approved") or {}).get(asset_id)
            if not isinstance(ap, dict) or ap.get("league_eligible") is False or (self.policy.get("licenses") and ap.get("license") not in self.policy["licenses"]) or (ap.get("license") and ap["license"] in (self.policy.get("denied_licenses") or ())):
                raise PermissionError("asset lacks frozen license and leakage approval")
    def _resolve_local_source(self, raw_id: str) -> tuple[Path | None, dict]:
        if self.catalog.is_file():
            matches = [(k, r) for k, r in self._catalog_entries() if r.get("id") == raw_id]
            if len(matches) > 1:
                raise PermissionError("asset inventory is ambiguous")
            if matches:
                sec_kind, row = matches[0]
                if row.get("complete") is False:
                    raise PermissionError("asset inventory is incomplete")
                local = (row.get("host_paths") or {}).get(self.host) or (row.get("host_paths") or {}).get("gpu16") or (row.get("asset_path") if row.get("host") in (None, self.host, "gpu16") else None)
                return (Path(local) if local else None), {**row, "kind": row.get("kind") or sec_kind}
            return None, {}
        cat_root = self.catalog.resolve()
        resolved_src = (cat_root / raw_id).resolve()
        if resolved_src == cat_root or not resolved_src.is_relative_to(cat_root):
            raise PermissionError(f"asset path escapes catalog root: {raw_id!r}")
        return (resolved_src if resolved_src.exists() else None), {}
    def _assert_slot_free(self, raw_id: str, slot: str) -> None:
        existing = list(self.delivery.ready_assets().values()) if self.delivery is not None else self.rows()
        for rec in existing:
            if isinstance(rec, dict) and rec.get("slot") == slot and rec.get("asset_id") not in (None, raw_id):
                raise PermissionError(f"asset_slot_collision: slot {slot!r} already bound to {rec.get('asset_id')!r}")
        if self.delivery is not None and (rp := self.delivery.receipts / f"{slot}.json").is_file():
            rc = read_json_safe(rp, {})
            if isinstance(rc, dict) and rc.get("asset_id") not in (None, raw_id):
                raise PermissionError(f"asset_slot_collision: slot {slot!r} already bound to {rc.get('asset_id')!r}")
    def request(self, asset_id: str, *, source=None, kaggle_ref=None, kind=None) -> dict:
        if not self.enabled:
            raise PermissionError("asset requests are disabled")
        raw_id = _validate_asset_id(asset_id)
        if raw_id in (self.policy.get("denied") or ()):
            raise PermissionError("asset explicitly denied by the task policy")
        slot = _slot(raw_id)
        with locked(self.lock_path):
            if self.delivery is not None:
                if self.verifier is None:
                    raise PermissionError("automatic asset delivery requires an asset verifier")
                dl = float(getattr(self.delivery, "deadline", None) or (time.time() + ASSET_REQUEST_SECONDS))
                stop = min(dl, self.delivery.clock() + ASSET_REQUEST_SECONDS)
                if hit := self.delivery.replay(raw_id, source, kaggle_ref, self.verifier, deadline=stop):
                    return hit
                self._assert_slot_free(raw_id, slot)
                checkpoint = lambda: (_ for _ in ()).throw(AssetDeferred("asset_request_deadline: exceeded time window")) if self.delivery.clock() >= stop else None
                checkpoint()
                resolved_src, cat_row = self._resolve_local_source(raw_id)
                remote = False
                if hasattr(self.verifier, "plan"):
                    if resolved_src is not None and resolved_src.exists():
                        row_meta = {**cat_row, "id": raw_id, "kind": kind or cat_row.get("kind") or "model", "source": source or cat_row.get("source") or cat_row.get("provenance")}
                        plan = self.verifier.plan(raw_id, row_meta, resolved_src, source=source, kaggle_ref=kaggle_ref, deadline=stop)
                    elif self.delivery.rules.get("allow_remote_fetch") and source:
                        plan = self.verifier.plan_remote(raw_id, kind, source=source, kaggle_ref=kaggle_ref, deadline=stop)
                        remote = True
                    else:
                        raise AssetDeferred(f"asset_not_local: {raw_id}")
                else:
                    raise PermissionError("automatic asset delivery requires an asset verifier")
                pkind, files = plan["kind"], plan["files"]
                sz = sum(int(f["size"]) for f in files.values())
                ready_vals = list(self.delivery.ready_assets().values())
                used_total = sum(int(r.get("bytes") or r.get("size_bytes") or 0) for r in ready_vals)
                used_class = sum(int(r.get("bytes") or r.get("size_bytes") or 0) for r in ready_vals if r.get("kind") == pkind)
                clim = (self.delivery.rules.get("classes") or {}).get(pkind) or {}
                asset_cap = min(int(clim.get("max_asset_bytes", ASSET_LIMITS["max_asset_bytes"])), ASSET_LIMITS["max_asset_bytes"])
                round_cap = min(int(self.delivery.rules.get("max_round_bytes", ASSET_LIMITS["max_round_bytes"])), ASSET_LIMITS["max_round_bytes"])
                class_cap = int(clim.get("max_round_bytes", round_cap))
                if sz > asset_cap or sz + used_total > round_cap or sz + used_class > class_cap:
                    raise PermissionError("asset_quota_exceeded: asset exceeds quota")
                if sz > shutil.disk_usage(self.delivery.root).free:
                    raise PermissionError("asset_quota_exceeded: shared disk space")
                if remote:
                    resolved_src = Path(self.verifier.materialize(plan, slot, deadline=stop, checkpoint=checkpoint)).resolve()
                    checkpoint()
                target = self.delivery.visible / slot
                with tempfile.TemporaryDirectory(prefix=".staging-", dir=self.delivery.root) as tmp:
                    staged = Path(tmp) / slot
                    staged.mkdir(mode=0o755)
                    for rel, ev in files.items():
                        orig, dst = (resolved_src / rel if resolved_src.is_dir() else resolved_src), staged / rel
                        if remote and orig.stat().st_dev == staged.stat().st_dev:
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            os.link(orig, dst)
                        else:
                            _copy_verified(orig, dst, ev, checkpoint)
                    check_meta = (self.verifier.check(staged, plan, deadline=stop) or {}) if hasattr(self.verifier, "check") else {}
                    dirs = [d for d in staged.rglob("*") if d.is_dir()]
                    try:
                        for d in dirs:
                            d.chmod(0o555)
                        if target.exists():
                            if target.is_dir():
                                for p in (target, *target.rglob("*")):
                                    with suppress(OSError):
                                        p.chmod(0o755 if p.is_dir() else 0o644)
                                shutil.rmtree(target)
                            else:
                                target.unlink()
                        staged.rename(target)
                        target.chmod(0o555)
                    except OSError:
                        for d in dirs:
                            with suppress(OSError):
                                d.chmod(0o755)
                        raise
                entry = {"asset_id": raw_id, "slot": slot, "state": "ready", "path": f"/assets/{slot}", "host_path": str(target), "kind": pkind, "version": plan.get("version"), "license": plan.get("license"), "source": plan.get("source") or source or "catalog", **({"requested_source": plan.get("requested_source") or source} if (plan.get("requested_source") or source) else {}), "bytes": sz, "size_bytes": sz, **(check_meta if isinstance(check_meta, dict) else {})}
                view = self.delivery.publish(raw_id, entry, target, source=entry["source"], requested_source=entry.get("requested_source"), kaggle_ref=kaggle_ref, extra=check_meta if isinstance(check_meta, dict) else None)
                rows = [r for r in self.rows() if r.get("asset_id") != raw_id]
                write_object(self.manifest_path, {"assets": [*rows, entry]})
                return {"ok": True, **view, "state": "ready"}
            rows = self.rows()
            if hit := next((r for r in rows if r.get("asset_id") == raw_id), None):
                return {"ok": True, "state": "ready", **hit}
            self._assert_slot_free(raw_id, slot)
            resolved_src, cat_row = self._resolve_local_source(raw_id)
            plan, check_meta, dl = None, {}, time.time() + ASSET_REQUEST_SECONDS
            if self.verifier is not None:
                if hasattr(self.verifier, "plan"):
                    if resolved_src is None or not resolved_src.exists():
                        raise AssetDeferred(f"asset_not_found: {raw_id}")
                    plan = self.verifier.plan(raw_id, {**cat_row, "id": raw_id, "kind": kind or cat_row.get("kind") or "model", "source": source or cat_row.get("source") or cat_row.get("provenance")}, resolved_src, source=source, kaggle_ref=kaggle_ref, deadline=dl)
                elif callable(self.verifier):
                    if resolved_src is None or not resolved_src.exists():
                        raise AssetDeferred(f"asset_not_found: {raw_id}")
                    if self.verifier(raw_id, resolved_src, source=source, kaggle_ref=kaggle_ref, kind=kind) is False:
                        raise PermissionError(f"asset verification rejected: {raw_id}")
                else:
                    if resolved_src is None or not resolved_src.exists():
                        raise AssetDeferred(f"asset_not_found: {raw_id}")
            else:
                self._check_policy(raw_id)
                if resolved_src is None or not resolved_src.exists():
                    raise AssetDeferred(f"asset_not_found: {raw_id}")
            sz, rem = sum(c.stat().st_size for c in artifact_items(resolved_src)), ASSET_LIMITS["max_round_bytes"] - sum(int(r.get("bytes") or 0) for r in rows)
            if sz > min(ASSET_LIMITS["max_asset_bytes"], rem):
                raise AssetDeferred("asset_quota_exceeded: asset exceeds quota")
            self.stage_dir.mkdir(parents=True, mode=0o755, exist_ok=True)
            dst = self.stage_dir / slot
            with tempfile.TemporaryDirectory(prefix=".stage-", dir=self.stage_dir) as tmp:
                sha = copy_artifact(resolved_src, tmp_dst := Path(tmp) / slot)
                if self.verifier is not None and plan is not None and hasattr(self.verifier, "check"):
                    check_meta = self.verifier.check(tmp_dst, plan, deadline=dl) or {}
                if dst.exists():
                    shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
                tmp_dst.replace(dst)
            entry = {"asset_id": raw_id, "slot": slot, "path": str(dst), "sha256": sha, "bytes": sz, "source": source or (plan or {}).get("source") or "catalog", "kind": kind or (plan or {}).get("kind"), **({"kaggle_route": check_meta.get("kaggle_route")} if isinstance(check_meta, dict) and check_meta.get("kaggle_route") else {})}
            write_object(self.manifest_path, {"assets": [*rows, entry]})
            return {"ok": True, "state": "staged", **entry}
