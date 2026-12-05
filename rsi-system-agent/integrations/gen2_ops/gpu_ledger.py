"""Whole-GPU claims sharing the existing gpu_sched state and lock."""
from dataclasses import dataclass
from math import isfinite
import os
from pathlib import Path
import time
from uuid import uuid4

from gen2_harness.gpu_switch import IDLE_MIB, SCHEDULER, TargetBusy

from ._host import locked, read_object, write_object


@dataclass(frozen=True)
class GpuContract:
    min_free_gib: float
    gpu_model_allowlist: tuple[str, ...] = ()
    gpu_count: int = 1

    def __post_init__(self):
        if (type(self.min_free_gib) not in (int, float) or not isfinite(self.min_free_gib)
                or self.min_free_gib <= 0 or type(self.gpu_count) is not int or self.gpu_count != 1
                or any(not isinstance(model, str) or not model.strip() for model in self.gpu_model_allowlist)):
            raise ValueError('expected one GPU with a positive free GiB threshold and an optional model allowlist')

    def eligible(self, card):
        return (card.free_mib >= self.min_free_gib * 1024 and card.foreign_mib < IDLE_MIB
                and card.total_mib - card.free_mib < IDLE_MIB
                and (not self.gpu_model_allowlist or any(model.casefold() in card.model.casefold()
                                                        for model in self.gpu_model_allowlist)))


class GpuLedger:
    def __init__(self, path=None, *, clock=time.time):
        self.path = Path(path or os.getenv('GPU_SCHED_STATE') or SCHEDULER)
        self.clock = clock

    def _load(self):
        state = read_object(self.path, 'global GPU scheduler state') if self.path.exists() else {'reservations': {}}
        if not isinstance(state.get('reservations'), dict) or any(
                not isinstance(row, dict) for row in state['reservations'].values()):
            raise ValueError('invalid global GPU reservations')
        return state

    @staticmethod
    def _taken(state, host, card):
        return any(row.get('active') and row.get('host') == host
                   and (row.get('index') == card.index or row.get('uuid') == card.uuid)
                   for row in state['reservations'].values())

    def available(self, host, cards, contract):
        with locked(self.path.with_suffix('.lock')):
            state = self._load()
            return [card for card in cards if contract.eligible(card) and not self._taken(state, host, card)]

    def claim(self, host, run_id, owner_pid, lease_until, contract, probe, *, container_name, index=None, gpu_uuid=None):
        with locked(self.path.with_suffix('.lock')):
            state = self._load()
            now = self.clock()
            if now >= lease_until:
                raise TargetBusy('GPU lease deadline expired')
            # The inventory is refreshed under the same lock as the competing legacy allocator.
            card = next((card for card in probe().values() if (index is None or card.index == index) and (gpu_uuid is None or card.uuid == gpu_uuid)
                         and contract.eligible(card) and not self._taken(state, host, card)), None)
            if card is None:
                raise TargetBusy('No eligible unreserved GPU')
            claim_id = 'g2-' + uuid4().hex[:20]
            state['reservations'][claim_id] = dict(
                job_id=claim_id, host=host, index=card.index, uuid=card.uuid, run_id=run_id,
                gpu_index=card.index, gpu_uuid=card.uuid,
                # Legacy GPU16 reaping follows owner_pid; Docker reservations need daemon proof.
                owner_pid=None, controller_pid=owner_pid, local_pid=None,
                container_name=container_name, container_id=None,
                lease_started_at=now, lease_until=lease_until, status='reserved',
                allocated_epoch=now, deadline_epoch=lease_until, active=True,
                exclusive=True, mib=card.total_mib,
            )
            write_object(self.path, state)
            return state['reservations'][claim_id].copy()

    def _update(self, lease, **changes):
        with locked(self.path.with_suffix('.lock')):
            state = self._load()
            row = state['reservations'].get(lease['job_id'])
            if not row or any(row[key] != lease[key] for key in ('run_id', 'controller_pid', 'gpu_uuid', 'container_name')):
                raise ValueError('GPU release does not match the original owner')
            if row['active']:
                row.update(changes)
                write_object(self.path, state)

    def for_container(self, host, run_id, name):
        with locked(self.path.with_suffix('.lock')):
            return next((row.copy() for row in self._load()['reservations'].values()
                         if row.get('active') and row.get('host') == host and row.get('run_id') == run_id
                         and row.get('container_name') == name), None)

    def bind_container(self, lease, container_id):
        if not lease.get('container_name') or len(container_id) != 64 or any(
                char not in '0123456789abcdef' for char in container_id):
            raise ValueError('Docker lease requires the full container ID')
        self._update(lease, container_id=container_id, status='running')
        lease.update(container_id=container_id, status='running')

    def release_container(self, lease, inspect, *, reason='finished'):
        container = lease.get('container_id') or lease.get('container_name')
        if not container:
            raise ValueError('missing Docker lease binding')
        inspection = inspect(container)
        if inspection not in {'not_running', 'removed'}:
            status = 'fault_docker_state_unknown' if inspection == 'unknown' else 'fault_container_running'
            self._update(lease, status=status)
            lease.update(status=status)
            return False
        self._update(lease, active=False, status='released', released_epoch=self.clock(),
                     ended={'kind': lease['host'], 'reason': reason, 'docker_state': inspection})
        lease.update(active=False, status='released')
        return True
