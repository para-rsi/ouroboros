"""GPU site catalog, contract matching, and file-locked GPU lease ledger."""
from dataclasses import make_dataclass
import re, socket, time
from pathlib import Path
from uuid import uuid4
from ._host import locked, read_json_safe, utc_iso, write_object
from .boundary import DISK4, LOCAL

LEASES, SCHEDULER = LOCAL / "state/gpu_leases.json", LOCAL / "state/gpu_scheduler.json"
IDLE_MIB, CONTENDED_MIB, MIN_FREE_MIB = 1024, 4096, 16384
HOST_ALIASES, DEFAULT_WORKER_ORDER = {"m7-model-gpu16": "gpu224"}, ("gpu52", "gpu81", "gpu16", "gpu03", "gpu224")
class TargetBusy(ValueError):
    pass
Card = make_dataclass("Card", [("index", int), ("uuid", str), ("model", str), ("total_mib", int), ("free_mib", int), ("foreign_mib", int, 0)], frozen=True)
_SiteBase = make_dataclass("_SiteBase", [("hostname", str), ("ip", str), ("cuda", str), ("python_env", Path, LOCAL / "runtimes/ml-py311"), ("gpu_model", str, "NVIDIA A100-SXM4-80GB"), ("gpu_count", int, 8), ("vram_gib", int, 80), ("vram_tier", str, "80g"), ("shared_cuda_root", Path, DISK4 / "runtimes/gen2-cuda-12.9-devel")], frozen=True)
class Site(_SiteBase):
    name, host = property(lambda self: self.hostname), property(lambda self: self.ip)
    ssh = property(lambda self: () if self.hostname == current_host() else ("ssh", "-o", "BatchMode=yes", self.ip))
_ContractBase = make_dataclass("_ContractBase", [("min_free_gib", float, 0.0), ("gpu_model_allowlist", tuple, ()), ("gpu_count", int, 1), ("vram_tier", str | None, None), ("allowed_hosts", tuple, ()), ("excluded_hosts", tuple, ())], frozen=True)
class GpuContract(_ContractBase):
    def eligible(self, card: Card) -> bool:
        return card.foreign_mib <= IDLE_MIB and card.free_mib >= max(MIN_FREE_MIB, int(self.min_free_gib * 1024)) and (not self.gpu_model_allowlist or any(m.lower() in card.model.lower() for m in self.gpu_model_allowlist))
SITES = {"gpu52": Site("gpu52", "172.28.4.52", "13.2", gpu_model="NVIDIA H100", gpu_count=6), "gpu16": Site("gpu16", "172.28.4.16", "12.9", gpu_count=7), "gpu03": Site("gpu03", "172.28.4.3", "13.2"), "gpu81": Site("gpu81", "172.28.4.81", "13.2"), "gpu224": Site("gpu224", "172.27.128.224", "12.4", gpu_model="NVIDIA GeForce RTX 3090", gpu_count=6, vram_gib=24, vram_tier="24g")}
def current_host() -> str:
    h = socket.gethostname().split(".")[0].lower()
    return HOST_ALIASES[h] if h in HOST_ALIASES else (f"gpu{int(m[1]):02d}" if (m := re.search(r"(?:^|-)gpu-?0*(\d+)$", h)) else h)
def site_matches_gpu_contract(site: Site, contract: GpuContract | None = None, *, min_free_gib: float = 0, gpu_model_allowlist=(), gpu_count: int = 1) -> bool:
    if contract is not None:
        min_free_gib, gpu_model_allowlist, gpu_count = contract.min_free_gib, contract.gpu_model_allowlist, contract.gpu_count
        if (contract.vram_tier and site.vram_tier != contract.vram_tier) or (contract.allowed_hosts and site.hostname not in contract.allowed_hosts) or (contract.excluded_hosts and site.hostname in contract.excluded_hosts):
            return False
    return site.vram_gib >= min_free_gib and site.gpu_count >= gpu_count and (not gpu_model_allowlist or any(m.lower() in site.gpu_model.lower() for m in gpu_model_allowlist))
select_worker_sites = lambda contract=None, *, min_free_gib=0, gpu_model_allowlist=(), gpu_count=1, preferred_order=DEFAULT_WORKER_ORDER: [SITES[n] for n in dict.fromkeys((*preferred_order, *SITES)) if n in SITES and site_matches_gpu_contract(SITES[n], contract, min_free_gib=min_free_gib, gpu_model_allowlist=gpu_model_allowlist, gpu_count=gpu_count)]
_cards_list = lambda raw: list(vals.values()) if isinstance(vals := (raw() if callable(raw) else raw), dict) else list(vals or ())
_row_uuids = lambda row: {str(u) for u in (*(row.get("gpu_uuids") or ()), row.get("uuid"), row.get("gpu_uuid")) if u}
_row_indices = lambda row: {int(i) for i in (*(row.get("gpu_indices") or row.get("indices") or ()), row.get("index"), row.get("gpu_index")) if i is not None}
class GpuLedger:
    def __init__(self, path: Path = LEASES, *, run_id: str = "run", host: str | None = None, probe_fn=None, clock=time.time):
        self.path, self.lock_path, self.run_id, self.host, self.probe_fn, self.clock = Path(path), Path(path).with_suffix(".lock"), str(run_id), host or current_host(), probe_fn, clock
    def _load(self) -> dict:
        if not isinstance(doc := read_json_safe(self.path, {}), dict):
            return {"reservations": {}, "borrow_slots": {}}
        now, res = float(self.clock()), dict(doc.get("reservations") or {})
        for i, r in enumerate(doc.get("leases") or ()):
            if isinstance(r, dict) and (not r.get("expires_at") or float(r["expires_at"]) > now):
                res.setdefault(jid := str(r.get("job_id") or f"legacy-{i}"), {**r, "job_id": jid, "active": r.get("active", True) is not False})
        return {"reservations": {k: v for k, v in res.items() if isinstance(v, dict) and (not v.get("expires_at") or float(v["expires_at"]) > now or not v.get("active"))}, "borrow_slots": {k: v for k, v in (doc.get("borrow_slots") or {}).items() if isinstance(v, dict)}}
    def _save(self, state: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_object(self.path, {**state, "updated_at": utc_iso(self.clock())})
    @staticmethod
    def _taken(state: dict, host: str, card: Card) -> bool:
        hl = str(host).lower()
        return any(r.get("active") and str(r.get("host") or "").lower() == hl and (card.uuid in _row_uuids(r) or card.index in _row_indices(r)) for r in state.get("reservations", {}).values()) or any(r.get("active", True) is not False and str(r.get("host") or "").lower() == hl and (card.uuid in _row_uuids(r) or card.index in _row_indices(r)) for r in state.get("borrow_slots", {}).values())
    def snapshot(self) -> tuple[list[dict], list[dict]]:
        with locked(self.lock_path):
            st = self._load()
            return [r.copy() for r in st["reservations"].values() if r.get("active")], [r.copy() for r in st["borrow_slots"].values()]
    active_leases = lambda self, *, host=None: [r for r in self.snapshot()[0] if host is None or str(r.get("host") or "").lower() == str(host).lower()]
    def available(self, host: str, cards, contract: GpuContract) -> list[Card]:
        with locked(self.lock_path):
            st = self._load()
            return [c for c in _cards_list(cards) if contract.eligible(c) and not self._taken(st, host, c)]
    @staticmethod
    def _build_group(rows: list[dict]) -> dict:
        ordered = sorted(rows, key=lambda r: int(r.get("gpu_index", r.get("index", 0))))
        return {**ordered[0], "job_ids": [r["job_id"] for r in ordered], "indices": [int(r["gpu_index"]) for r in ordered], "gpu_indices": [int(r["gpu_index"]) for r in ordered], "gpu_uuids": [str(r["gpu_uuid"]) for r in ordered], "gpu_count": len(ordered)}
    def claim_group(self, host, run_id, owner_pid, lease_until, contract, probe, *, container_name, count=None, indices=None, gpu_uuids=None) -> dict:
        req_i, req_u = (tuple(int(i) for i in indices) if indices is not None else None), (tuple(str(u) for u in gpu_uuids) if gpu_uuids is not None else None)
        need = max(1, int(count or (len(req_i) if req_i else (len(req_u) if req_u else getattr(contract, "gpu_count", 1) or 1))))
        with locked(self.lock_path):
            st, now = self._load(), float(self.clock())
            if now >= float(lease_until):
                raise TargetBusy("GPU lease deadline expired")
            elig = [c for c in _cards_list(probe) if (contract is None or contract.eligible(c)) and not self._taken(st, host, c) and (req_i is None or c.index in set(req_i)) and (req_u is None or c.uuid in set(req_u))]
            if len(elig) < need:
                raise TargetBusy(f"need {need} idle GPU(s) on {host}, found {len(elig)}")
            picks = sorted(elig, key=lambda c: c.free_mib, reverse=True)[:need]
            rows = []
            for c in picks:
                jid = "g2-" + uuid4().hex[:16]
                row = {"job_id": jid, "run_id": str(run_id), "host": str(host), "owner_pid": int(owner_pid), "controller_pid": int(owner_pid), "container_name": str(container_name), "container_id": None, "uuid": c.uuid, "gpu_uuid": c.uuid, "index": c.index, "gpu_index": c.index, "gpu_uuids": [x.uuid for x in picks], "indices": [x.index for x in picks], "gpu_indices": [x.index for x in picks], "active": True, "exclusive": True, "status": "reserved", "acquired_at": utc_iso(now), "expires_at": float(lease_until)}
                st["reservations"][jid] = row
                rows.append(row)
            self._save(st)
            return self._build_group(rows)
    claim = lambda self, host, run_id, owner_pid, lease_until, contract, probe, *, container_name, index=None, gpu_uuid=None, count=None, indices=None, gpu_uuids=None: self.claim_group(host, run_id, owner_pid, lease_until, contract, probe, container_name=container_name, count=count, indices=(index,) if (indices is None and index is not None) else indices, gpu_uuids=(gpu_uuid,) if (gpu_uuids is None and gpu_uuid is not None) else gpu_uuids)
    def acquire(self, request: str = "auto", *, contract: GpuContract | None = None, ttl_sec: float = 14400.0, host: str | None = None, run_id: str | None = None, owner_pid: int = 0, container_name: str | None = None, probe=None, count=None, indices=None, gpu_index=None) -> dict:
        h, rid, pfn = host or self.host, run_id or self.run_id, (probe if probe is not None else self.probe_fn)
        def _p():
            if pfn is None:
                return [Card(0, request, "GPU", 81920, 81920, 0)] if request.startswith("GPU-") else []
            try:
                return pfn(h) if callable(pfn) else pfn
            except TypeError:
                return pfn()
        return self.claim(h, rid, owner_pid, float(self.clock()) + float(ttl_sec), None if request.startswith("GPU-") else (contract or GpuContract()), _p, container_name=container_name or rid, index=gpu_index, gpu_uuid=request if request.startswith("GPU-") else None, count=count, indices=indices)
    def for_container(self, host: str, run_id: str, name: str) -> dict | None:
        with locked(self.lock_path):
            rows = [r.copy() for r in self._load()["reservations"].values() if r.get("active") and str(r.get("host") or "").lower() == str(host).lower() and r.get("run_id") == str(run_id) and r.get("container_name") == str(name)]
            return self._build_group(rows) if rows else None
    def bind_container(self, lease: dict, container_id: str) -> None:
        if not isinstance(lease, dict) or not container_id:
            raise ValueError("Docker lease requires container ID")
        with locked(self.lock_path):
            st = self._load()
            for jid in (lease.get("job_ids") or ([lease["job_id"]] if lease.get("job_id") else [])):
                if jid in st["reservations"]:
                    st["reservations"][jid].update(container_id=str(container_id), status="running")
            self._save(st)
        lease.update(container_id=str(container_id), status="running")
    def release(self, lease: dict | None, *, reason: str = "finished") -> bool:
        if not isinstance(lease, dict):
            return False
        jids, lu = set(lease.get("job_ids") or ([lease["job_id"]] if lease.get("job_id") else [])), _row_uuids(lease)
        with locked(self.lock_path):
            st, changed = self._load(), False
            for jid, row in list(st["reservations"].items()):
                if row.get("active") and ((jids and jid in jids) or (row.get("run_id") == lease.get("run_id") and bool(_row_uuids(row) & lu))):
                    row.update(active=False, status="released", released_epoch=float(self.clock()), ended={"reason": reason})
                    changed = True
            if changed:
                self._save(st)
                lease.update(active=False, status="released")
            return changed
    def release_container(self, lease: dict | None, inspect_or_remove=None, *, reason: str = "finished") -> bool:
        if not isinstance(lease, dict):
            return False
        if callable(inspect_or_remove) and (tgt := lease.get("container_id") or lease.get("container_name")):
            try:
                if (res := inspect_or_remove(tgt)) in ("running", "unknown", "exists", False):
                    lease["status"] = "fault_docker_state_unknown" if res == "unknown" else "fault_container_running"
                    return False
            except Exception:
                return False
        return self.release(lease, reason=reason)
    @staticmethod
    def unallocated_borrow_mib(slots: list[dict], host: str, gpu_index: int, gpu_uuid: str, *, proc_used_by_container: dict[str, int] | None = None) -> int:
        hl, um = str(host).lower(), proc_used_by_container or {}
        return sum(max(0, int(sl.get("budget_mib") or 0) - int(um.get(str(sl.get("container_name") or ""), 0))) for sl in slots if sl.get("active", True) is not False and str(sl.get("host") or "").lower() == hl and (sl.get("gpu_uuid") == gpu_uuid or sl.get("gpu_index") == gpu_index))
    def reserve_borrow_slot(self, *, host: str, gpu_index: int, gpu_uuid: str, job_id: str, run_id: str, container_name: str, fresh_usable_mib: int, requested_budget_mib: int, need_mib: int, expires_at: float, proc_used_by_container: dict[str, int] | None = None) -> tuple[str, int, int]:
        hl, sid = str(host).lower(), "g2b-" + uuid4().hex[:16]
        with locked(self.lock_path):
            st, now = self._load(), float(self.clock())
            if now >= float(expires_at):
                raise TargetBusy("GPU borrow deadline expired")
            if any(r.get("active") and r.get("exclusive", True) is not False and str(r.get("host") or "").lower() == hl and (gpu_uuid in _row_uuids(r) or gpu_index in _row_indices(r)) for r in st["reservations"].values()):
                raise TargetBusy(f"GPU {hl}:{gpu_index} is exclusively leased")
            adj = max(0, int(fresh_usable_mib) - self.unallocated_borrow_mib(list(st["borrow_slots"].values()), hl, gpu_index, gpu_uuid, proc_used_by_container=proc_used_by_container))
            adm = min(int(requested_budget_mib), adj)
            if adj <= 0 or adm <= 0 or adm < int(need_mib):
                raise TargetBusy(f"GPU {hl}:{gpu_index} borrow capacity exhausted")
            st["borrow_slots"][sid] = {"slot_id": sid, "job_id": str(job_id), "run_id": str(run_id), "host": hl, "gpu_index": int(gpu_index), "index": int(gpu_index), "gpu_uuid": str(gpu_uuid), "uuid": str(gpu_uuid), "container_name": str(container_name), "budget_mib": int(adm), "active": True, "status": "active", "created_at": now, "expires_at": float(expires_at)}
            self._save(st)
            return sid, int(adm), int(adj)
    def release_borrow_slot(self, slot_id: str) -> None:
        if slot_id:
            with locked(self.lock_path):
                if (st := self._load())["borrow_slots"].pop(slot_id, None) is not None:
                    self._save(st)
    def mark_borrow_slot_unverified(self, slot_id: str, warning: str) -> None:
        if slot_id:
            with locked(self.lock_path):
                if isinstance(row := (st := self._load())["borrow_slots"].get(slot_id), dict):
                    row.update(status="cleanup_unverified", warning=str(warning)[:200])
                    self._save(st)
