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
                or self.min_free_gib <= 0 or type(self.gpu_count) is not int or not 1 <= self.gpu_count <= 8
                or any(not isinstance(model, str) or not model.strip() for model in self.gpu_model_allowlist)):
            raise ValueError('expected 1..8 GPUs with a positive free GiB threshold and an optional model allowlist')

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
        if not self.path.exists():
            return {'reservations': {}, 'borrow_slots': {}}
        state = read_object(self.path, 'global GPU scheduler state')
        if not isinstance(state.get('reservations'), dict) or any(
                not isinstance(row, dict) for row in state['reservations'].values()):
            raise ValueError('invalid global GPU reservations')
        borrow = state.get('borrow_slots')
        if borrow is None:
            state['borrow_slots'] = {}
        elif not isinstance(borrow, dict) or any(not isinstance(row, dict) for row in borrow.values()):
            raise ValueError('invalid global GPU borrow slots')
        return state

    @staticmethod
    def _taken(state, host, card):
        host_l = str(host).lower()
        if any(row.get('active') and str(row.get('host') or '').lower() == host_l
               and (row.get('index') == card.index or row.get('gpu_index') == card.index
                    or row.get('uuid') == card.uuid or row.get('gpu_uuid') == card.uuid)
               for row in state['reservations'].values()):
            return True
        return any(
            row.get('active', True) is not False
            and str(row.get('host') or '').lower() == host_l
            and (row.get('gpu_index') == card.index or row.get('index') == card.index
                 or row.get('gpu_uuid') == card.uuid or row.get('uuid') == card.uuid)
            for row in state.get('borrow_slots', {}).values()
        )

    def available(self, host, cards, contract):
        with locked(self.path.with_suffix('.lock')):
            state = self._load()
            return [card for card in cards if contract.eligible(card) and not self._taken(state, host, card)]

    @staticmethod
    def _lease_job_ids(lease):
        ids = lease.get('job_ids')
        if isinstance(ids, list) and ids:
            return list(ids)
        return [lease['job_id']]

    @staticmethod
    def _build_group_lease(rows):
        ordered = sorted(rows, key=lambda r: int(r['gpu_index']))
        first = ordered[0].copy()
        first['job_ids'] = [r['job_id'] for r in ordered]
        first['gpu_indices'] = [int(r['gpu_index']) for r in ordered]
        first['gpu_uuids'] = [str(r['gpu_uuid']) for r in ordered]
        first['gpu_count'] = len(ordered)
        return first

    def claim_group(
        self,
        host,
        run_id,
        owner_pid,
        lease_until,
        contract,
        probe,
        *,
        container_name,
        count=None,
        indices=None,
        gpu_uuids=None,
    ):
        """Atomically acquire N eligible idle GPUs on one host (all-or-nothing, zero partial leak)."""
        req_indices = tuple(int(i) for i in indices) if indices is not None else None
        req_uuids = tuple(str(u) for u in gpu_uuids) if gpu_uuids is not None else None
        if req_indices is not None and len(set(req_indices)) != len(req_indices):
            raise ValueError('duplicate GPU indices requested')
        if req_uuids is not None and len(set(req_uuids)) != len(req_uuids):
            raise ValueError('duplicate GPU UUIDs requested')
        n = count if count is not None else (len(req_indices) if req_indices is not None else (
            len(req_uuids) if req_uuids is not None else contract.gpu_count))
        if type(n) is not int or not 1 <= n <= 8:
            raise ValueError('GPU group count must be an integer between 1 and 8')
        if req_indices is not None and len(req_indices) != n:
            raise ValueError('requested GPU indices count differs from --gpus count')
        if req_uuids is not None and len(req_uuids) != n:
            raise ValueError('requested GPU UUIDs count differs from --gpus count')

        with locked(self.path.with_suffix('.lock')):
            state = self._load()
            now = self.clock()
            if now >= lease_until:
                raise TargetBusy('GPU lease deadline expired')
            # The inventory is refreshed under the same lock as the competing legacy allocator.
            inventory = probe()
            ordered_cards = [inventory[idx] for idx in sorted(inventory)]
            if req_indices is not None:
                selected = []
                for idx in req_indices:
                    card = inventory.get(idx)
                    if card is None or not contract.eligible(card) or self._taken(state, host, card):
                        raise TargetBusy(f'Requested GPU index {idx} is unavailable or busy; acquired 0 of {n}')
                    selected.append(card)
            elif req_uuids is not None:
                by_uuid = {c.uuid: c for c in ordered_cards}
                selected = []
                for u in req_uuids:
                    card = by_uuid.get(u)
                    if card is None or not contract.eligible(card) or self._taken(state, host, card):
                        raise TargetBusy(f'Requested GPU UUID {u} is unavailable or busy; acquired 0 of {n}')
                    selected.append(card)
            else:
                eligible = [c for c in ordered_cards if contract.eligible(c) and not self._taken(state, host, c)]
                if len(eligible) < n:
                    raise TargetBusy(f'No eligible unreserved GPUs (need {n}, found {len(eligible)})')
                selected = eligible[:n]

            group_id = ('g2g-' + uuid4().hex[:16]) if n > 1 else None
            created_rows = []
            for card in selected:
                claim_id = 'g2-' + uuid4().hex[:20]
                row = dict(
                    job_id=claim_id, group_id=group_id, host=host, index=card.index, uuid=card.uuid, run_id=run_id,
                    gpu_index=card.index, gpu_uuid=card.uuid,
                    # Legacy GPU16 reaping follows owner_pid; Docker reservations need daemon proof.
                    owner_pid=None, controller_pid=owner_pid, local_pid=None,
                    container_name=container_name, container_id=None,
                    lease_started_at=now, lease_until=lease_until, status='reserved',
                    allocated_epoch=now, deadline_epoch=lease_until, active=True,
                    exclusive=True, mib=card.total_mib,
                )
                state['reservations'][claim_id] = row
                created_rows.append(row)
            write_object(self.path, state)
            return self._build_group_lease(created_rows)

    def claim(self, host, run_id, owner_pid, lease_until, contract, probe, *, container_name, index=None, gpu_uuid=None,
              count=None, indices=None, gpu_uuids=None):
        if indices is None and index is not None:
            indices = (index,)
        if gpu_uuids is None and gpu_uuid is not None:
            gpu_uuids = (gpu_uuid,)
        return self.claim_group(
            host, run_id, owner_pid, lease_until, contract, probe,
            container_name=container_name, count=count, indices=indices, gpu_uuids=gpu_uuids,
        )

    def _update(self, lease, **changes):
        job_ids = self._lease_job_ids(lease)
        expected_uuids = set(lease.get('gpu_uuids') or [lease['gpu_uuid']])
        with locked(self.path.with_suffix('.lock')):
            state = self._load()
            rows = []
            for jid in job_ids:
                row = state['reservations'].get(jid)
                if (not row or row['run_id'] != lease['run_id']
                        or row['controller_pid'] != lease['controller_pid']
                        or row['container_name'] != lease['container_name']
                        or row['gpu_uuid'] not in expected_uuids):
                    raise ValueError('GPU release does not match the original owner')
                rows.append(row)
            changed = False
            for row in rows:
                if row['active']:
                    row.update(changes)
                    changed = True
            if changed:
                write_object(self.path, state)

    def for_container(self, host, run_id, name):
        with locked(self.path.with_suffix('.lock')):
            rows = [
                row.copy() for row in self._load()['reservations'].values()
                if row.get('active') and row.get('host') == host and row.get('run_id') == run_id
                and row.get('container_name') == name
            ]
            if not rows:
                return None
            return self._build_group_lease(rows)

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
