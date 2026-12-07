"""Pure-plumbing GPU inventory, cluster site registry (including gpu224), and shared GPU ledger."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import os
from pathlib import Path
import re
import socket
import time
from uuid import uuid4

from ._host import locked, read_object, write_object
from .boundary import DISK4

CONTENDED_MIB = 8 * 1024
MIN_FREE_MIB = 24 * 1024
IDLE_MIB = 2 * 1024
LEASES = Path("/mnt/disk3/zengzhitao/rsi-gpu-leases")
SCHEDULER = Path("/mnt/disk3/zengzhitao/rsi-global-gpu-sched.json")

HOST_ALIASES = {"m7-model-gpu16": "gpu224"}


def current_host() -> str:
    hostname = socket.gethostname().split(".")[0].lower()
    if hostname in HOST_ALIASES:
        return HOST_ALIASES[hostname]
    match = re.search(r"(?:^|-)gpu-?0*(\d+)$", hostname)
    return f"gpu{int(match[1]):02d}" if match else hostname


@dataclass(frozen=True)
class Card:
    index: int
    uuid: str
    model: str
    total_mib: int
    free_mib: int
    foreign_mib: int


class TargetBusy(ValueError):
    """Raised when requested GPU resources are unavailable or already leased."""


@dataclass(frozen=True)
class Site:
    hostname: str
    ip: str
    cuda: str
    python_env: Path = Path("/mnt/zt/local/runtimes/ml-py311")
    gpu_model: str = "NVIDIA A100-SXM4-80GB"
    gpu_count: int = 8
    vram_gib: int = 80
    vram_tier: str = "80g"
    shared_cuda_root: Path = DISK4 / "runtimes/gen2-cuda-12.9-devel"

    @property
    def cuda_root(self) -> Path:
        return Path(f"/usr/local/cuda-{self.cuda}")

    @property
    def ssh(self) -> list[str]:
        return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", f"zengzhitao@{self.ip}"]


SITES = {
    "gpu52": Site("gpu52", "172.28.4.52", "13.2", gpu_model="NVIDIA H100", gpu_count=6, vram_gib=80, vram_tier="80g"),
    "gpu16": Site("gpu16", "172.28.4.16", "12.9", gpu_model="NVIDIA A100-SXM4-80GB", gpu_count=7, vram_gib=80, vram_tier="80g"),
    "gpu03": Site("gpu03", "172.28.4.3", "13.2", gpu_model="NVIDIA A100-SXM4-80GB", gpu_count=8, vram_gib=80, vram_tier="80g"),
    "gpu81": Site("gpu81", "172.28.4.81", "13.2", gpu_model="NVIDIA A100-SXM4-80GB", gpu_count=8, vram_gib=80, vram_tier="80g"),
    "gpu224": Site("gpu224", "172.27.128.224", "12.4", gpu_model="NVIDIA GeForce RTX 3090", gpu_count=6, vram_gib=24, vram_tier="24g"),
}
DEFAULT_WORKER_ORDER = ("gpu52", "gpu81", "gpu16", "gpu03", "gpu224")


def site_matches_gpu_contract(site: Site, *, min_free_gib: float = 0, gpu_model_allowlist=(), gpu_count: int = 1) -> bool:
    if min_free_gib and site.vram_gib < float(min_free_gib):
        return False
    if gpu_count and site.gpu_count < int(gpu_count):
        return False
    if gpu_model_allowlist and not any(
        model.casefold() in site.gpu_model.casefold() for model in gpu_model_allowlist
    ):
        return False
    return True


def select_worker_sites(*, min_free_gib: float = 0, gpu_model_allowlist=(), gpu_count: int = 1,
                        preferred_order=DEFAULT_WORKER_ORDER) -> list[Site]:
    ordered = []
    seen = set()
    for name in (*preferred_order, *SITES):
        if name in seen or name not in SITES:
            continue
        seen.add(name)
        site = SITES[name]
        if site_matches_gpu_contract(
            site, min_free_gib=min_free_gib, gpu_model_allowlist=gpu_model_allowlist, gpu_count=gpu_count,
        ):
            ordered.append(site)
    return ordered


@dataclass(frozen=True)
class GpuContract:
    min_free_gib: float
    gpu_model_allowlist: tuple[str, ...] = ()
    gpu_count: int = 1

    def __post_init__(self):
        if (
            type(self.min_free_gib) not in (int, float)
            or not isfinite(self.min_free_gib)
            or self.min_free_gib <= 0
            or type(self.gpu_count) is not int
            or not 1 <= self.gpu_count <= 8
            or any(not isinstance(model, str) or not model.strip() for model in self.gpu_model_allowlist)
        ):
            raise ValueError("expected 1..8 GPUs with a positive free GiB threshold and an optional model allowlist")

    def eligible(self, card: Card) -> bool:
        return (
            card.free_mib >= self.min_free_gib * 1024
            and card.foreign_mib < IDLE_MIB
            and card.total_mib - card.free_mib < IDLE_MIB
            and (
                not self.gpu_model_allowlist
                or any(model.casefold() in card.model.casefold() for model in self.gpu_model_allowlist)
            )
        )


class GpuLedger:
    """Whole-GPU claims sharing the global gpu_sched state and advisory lock."""

    def __init__(self, path=None, *, clock=time.time):
        self.path = Path(path or os.getenv("GPU_SCHED_STATE") or SCHEDULER)
        self.clock = clock

    def _load(self) -> dict:
        state = read_object(self.path, "global GPU scheduler state") if self.path.exists() else {"reservations": {}}
        if not isinstance(state.get("reservations"), dict) or any(
            not isinstance(row, dict) for row in state["reservations"].values()
        ):
            raise ValueError("invalid global GPU reservations")
        return state

    @staticmethod
    def _taken(state: dict, host: str, card: Card) -> bool:
        return any(
            row.get("active")
            and row.get("host") == host
            and (row.get("index") == card.index or row.get("uuid") == card.uuid)
            for row in state["reservations"].values()
        )

    def available(self, host: str, cards, contract: GpuContract) -> list[Card]:
        with locked(self.path.with_suffix(".lock")):
            state = self._load()
            return [card for card in cards if contract.eligible(card) and not self._taken(state, host, card)]

    @staticmethod
    def _lease_job_ids(lease: dict) -> list[str]:
        ids = lease.get("job_ids")
        if isinstance(ids, list) and ids:
            return list(ids)
        return [lease["job_id"]]

    @staticmethod
    def _build_group_lease(rows: list[dict]) -> dict:
        ordered = sorted(rows, key=lambda r: int(r["gpu_index"]))
        first = ordered[0].copy()
        first["job_ids"] = [r["job_id"] for r in ordered]
        first["gpu_indices"] = [int(r["gpu_index"]) for r in ordered]
        first["gpu_uuids"] = [str(r["gpu_uuid"]) for r in ordered]
        first["gpu_count"] = len(ordered)
        return first

    def claim_group(
        self,
        host: str,
        run_id: str,
        owner_pid: int,
        lease_until: float,
        contract: GpuContract,
        probe,
        *,
        container_name: str,
        count: int | None = None,
        indices=None,
        gpu_uuids=None,
    ) -> dict:
        req_indices = tuple(int(i) for i in indices) if indices is not None else None
        req_uuids = tuple(str(u) for u in gpu_uuids) if gpu_uuids is not None else None
        if req_indices is not None and len(set(req_indices)) != len(req_indices):
            raise ValueError("duplicate GPU indices requested")
        if req_uuids is not None and len(set(req_uuids)) != len(req_uuids):
            raise ValueError("duplicate GPU UUIDs requested")
        n = count if count is not None else (
            len(req_indices) if req_indices is not None else (
                len(req_uuids) if req_uuids is not None else contract.gpu_count
            )
        )
        if type(n) is not int or not 1 <= n <= 8:
            raise ValueError("GPU group count must be an integer between 1 and 8")
        if req_indices is not None and len(req_indices) != n:
            raise ValueError("requested GPU indices count differs from --gpus count")
        if req_uuids is not None and len(req_uuids) != n:
            raise ValueError("requested GPU UUIDs count differs from --gpus count")

        with locked(self.path.with_suffix(".lock")):
            state = self._load()
            now = self.clock()
            if now >= lease_until:
                raise TargetBusy("GPU lease deadline expired")
            inventory = probe()
            ordered_cards = [inventory[idx] for idx in sorted(inventory)]
            if req_indices is not None:
                selected = []
                for idx in req_indices:
                    card = inventory.get(idx)
                    if card is None or not contract.eligible(card) or self._taken(state, host, card):
                        raise TargetBusy(f"Requested GPU index {idx} is unavailable or busy; acquired 0 of {n}")
                    selected.append(card)
            elif req_uuids is not None:
                by_uuid = {c.uuid: c for c in ordered_cards}
                selected = []
                for u in req_uuids:
                    card = by_uuid.get(u)
                    if card is None or not contract.eligible(card) or self._taken(state, host, card):
                        raise TargetBusy(f"Requested GPU UUID {u} is unavailable or busy; acquired 0 of {n}")
                    selected.append(card)
            else:
                eligible = [c for c in ordered_cards if contract.eligible(c) and not self._taken(state, host, c)]
                if len(eligible) < n:
                    raise TargetBusy(f"No eligible unreserved GPUs (need {n}, found {len(eligible)})")
                selected = eligible[:n]

            group_id = ("g2g-" + uuid4().hex[:16]) if n > 1 else None
            created_rows = []
            for card in selected:
                claim_id = "g2-" + uuid4().hex[:20]
                row = dict(
                    job_id=claim_id, group_id=group_id, host=host, index=card.index, uuid=card.uuid, run_id=run_id,
                    gpu_index=card.index, gpu_uuid=card.uuid,
                    owner_pid=None, controller_pid=owner_pid, local_pid=None,
                    container_name=container_name, container_id=None,
                    lease_started_at=now, lease_until=lease_until, status="reserved",
                    allocated_epoch=now, deadline_epoch=lease_until, active=True,
                    exclusive=True, mib=card.total_mib,
                )
                state["reservations"][claim_id] = row
                created_rows.append(row)
            write_object(self.path, state)
            return self._build_group_lease(created_rows)

    def claim(self, host, run_id, owner_pid, lease_until, contract, probe, *, container_name,
              index=None, gpu_uuid=None, count=None, indices=None, gpu_uuids=None):
        if indices is None and index is not None:
            indices = (index,)
        if gpu_uuids is None and gpu_uuid is not None:
            gpu_uuids = (gpu_uuid,)
        return self.claim_group(
            host, run_id, owner_pid, lease_until, contract, probe,
            container_name=container_name, count=count, indices=indices, gpu_uuids=gpu_uuids,
        )

    def _update(self, lease: dict, **changes) -> None:
        job_ids = self._lease_job_ids(lease)
        expected_uuids = set(lease.get("gpu_uuids") or [lease["gpu_uuid"]])
        with locked(self.path.with_suffix(".lock")):
            state = self._load()
            rows = []
            for jid in job_ids:
                row = state["reservations"].get(jid)
                if (
                    not row
                    or row["run_id"] != lease["run_id"]
                    or row["controller_pid"] != lease["controller_pid"]
                    or row["container_name"] != lease["container_name"]
                    or row["gpu_uuid"] not in expected_uuids
                ):
                    raise ValueError("GPU release does not match the original owner")
                rows.append(row)
            changed = False
            for row in rows:
                if row["active"]:
                    row.update(changes)
                    changed = True
            if changed:
                write_object(self.path, state)

    def for_container(self, host: str, run_id: str, name: str) -> dict | None:
        with locked(self.path.with_suffix(".lock")):
            rows = [
                row.copy() for row in self._load()["reservations"].values()
                if row.get("active") and row.get("host") == host and row.get("run_id") == run_id
                and row.get("container_name") == name
            ]
            if not rows:
                return None
            return self._build_group_lease(rows)

    def bind_container(self, lease: dict, container_id: str) -> None:
        if not lease.get("container_name") or len(container_id) != 64 or any(
            char not in "0123456789abcdef" for char in container_id
        ):
            raise ValueError("Docker lease requires the full container ID")
        self._update(lease, container_id=container_id, status="running")
        lease.update(container_id=container_id, status="running")

    def release_container(self, lease: dict, inspect, *, reason: str = "finished") -> bool:
        container = lease.get("container_id") or lease.get("container_name")
        if not container:
            raise ValueError("missing Docker lease binding")
        inspection = inspect(container)
        if inspection not in {"not_running", "removed"}:
            status = "fault_docker_state_unknown" if inspection == "unknown" else "fault_container_running"
            self._update(lease, status=status)
            lease.update(status=status)
            return False
        self._update(
            lease, active=False, status="released", released_epoch=self.clock(),
            ended={"kind": lease["host"], "reason": reason, "docker_state": inspection},
        )
        lease.update(active=False, status="released")
        return True
