"""Observe local NVIDIA cards and reserve a replacement before ending a turn."""
import csv
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import subprocess
from threading import Lock

CONTENDED_MIB = 8 * 1024
MIN_FREE_MIB = 24 * 1024
IDLE_MIB = 2 * 1024
LEASES = Path('/mnt/disk3/zengzhitao/rsi-gpu-leases')
SCHEDULER = Path('/mnt/disk3/zengzhitao/rsi-global-gpu-sched.json')


@dataclass(frozen=True)
class Card:
    index: int
    uuid: str
    model: str
    total_mib: int
    free_mib: int
    foreign_mib: int


def _query(fields, kind):
    output = subprocess.check_output(
        ['nvidia-smi', f'--query-{kind}={fields}', '--format=csv,noheader,nounits'],
        text=True, timeout=3, stderr=subprocess.DEVNULL)
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def sandbox_pids(root):
    """Use host-visible PIDs, including descendants adopted by the namespace init."""
    pending, seen = [root] if root else [], set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        for children in Path(f'/proc/{pid}/task').glob('*/children'):
            try:
                pending.extend(map(int, children.read_text().split()))
            except OSError:  # The task may have exited during enumeration.
                continue
    return seen


def inventory(root_pid=None):
    cards = _query('index,uuid,name,memory.total,memory.free', 'gpu')
    apps = _query('pid,gpu_uuid,used_memory', 'compute-apps')
    owned, external = sandbox_pids(root_pid), {}
    for pid, uuid, mib in apps:
        if int(pid) not in owned:
            external[uuid] = external.get(uuid, 0) + (int(mib) if mib.isdecimal() else CONTENDED_MIB + 1)
    return {int(index): Card(int(index), uuid, model, int(total), int(free), external.get(uuid, 0))
            for index, uuid, model, total, free in cards}


def card_inventory(root_pid=None):
    try:
        return inventory(root_pid)
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


class TargetBusy(ValueError):
    pass


class GpuSwitch:
    def __init__(self, index, hostname, *, leases=None, scheduler=None, claim_idle=False,
                 check_reservations=False, min_free_mib=MIN_FREE_MIB):
        self.index, self.hostname = index, hostname
        self.leases = leases if leases is not None else Path(os.getenv('RSI_GPU_LEASES_DIR') or LEASES)
        self.scheduler = scheduler if scheduler is not None else Path(os.getenv('GPU_SCHED_STATE') or SCHEDULER)
        self.mutex = Lock()
        self.current = self.pending = None
        self.claim_idle = claim_idle
        self.check_reservations = check_reservations
        self.min_free_mib = int(min_free_mib)
        allow = os.getenv('RSI_GPU_ALLOWED_INDICES')
        self.allowed = {int(index) for index in allow.split(',')} if allow else None

    def _required_free_mib(self, card):
        return min(self.min_free_mib, max(0, card.total_mib - IDLE_MIB))

    def _lock(self, index):
        path = self.leases / f'{self.hostname}_gpu{index}.lock'
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o660)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise
        return fd

    def __enter__(self):
        if self.index is not None:
            self.leases.mkdir(mode=0o770, exist_ok=True)
            try:
                self.current = self._lock(self.index)
            except BlockingIOError:
                if self.claim_idle or self.check_reservations:
                    raise TargetBusy('Target GPU lease is already held') from None
                raise
            if self.claim_idle:
                try:
                    card = card_inventory().get(self.index)
                    reservations = self._reservations()
                    if (card is None or reservations is None or card.total_mib - card.free_mib >= IDLE_MIB
                            or not self._unreserved(card, reservations)):
                        raise TargetBusy('Target GPU is no longer idle')
                except BaseException:
                    os.close(self.current)
                    raise
            elif self.check_reservations:
                try:
                    reservations = self._reservations()
                    if reservations is None or self._is_reserved(self.index, reservations):
                        raise TargetBusy('Target GPU is reserved in global scheduler')
                    if any(
                        self._row_matches_host(row)
                        and row.get('index') is None and row.get('gpu_index') is None
                        and (row.get('uuid') is not None or row.get('gpu_uuid') is not None)
                        for row in reservations
                    ):
                        card = card_inventory().get(self.index)
                        if card is not None and self._is_reserved(self.index, reservations, uuid=card.uuid):
                            raise TargetBusy('Target GPU is reserved in global scheduler')
                except BaseException:
                    os.close(self.current)
                    raise
        return self

    def __exit__(self, *_):
        if self.pending:
            os.close(self.pending[1])
        if self.current is not None:
            os.close(self.current)

    @staticmethod
    def _row_is_active(row):
        if 'active' in row:
            return bool(row['active'])
        return bool(row.get('slot_id') or row.get('status') in ('active', 'cleanup_unverified'))

    def _row_matches_host(self, row):
        return self._row_is_active(row) and str(row.get('host') or '').lower() == str(self.hostname).lower()

    def _is_reserved(self, index, rows, *, uuid=None):
        return any(
            self._row_matches_host(row) and (
                row.get('index') == index
                or row.get('gpu_index') == index
                or (uuid is not None and (row.get('uuid') == uuid or row.get('gpu_uuid') == uuid))
            )
            for row in rows
        )

    def _unreserved(self, card, rows):
        return ((self.allowed is None or card.index in self.allowed) and card.free_mib >= self._required_free_mib(card)
                and card.foreign_mib < IDLE_MIB and not self._is_reserved(card.index, rows, uuid=card.uuid))

    def _reservations(self):
        try:
            state = json.loads(self.scheduler.read_bytes())
            rows = state['reservations']
            if not (isinstance(rows, dict) and all(isinstance(row, dict) for row in rows.values())):
                return None
            borrow = state.get('borrow_slots')
            if borrow is None:
                borrow_rows = ()
            elif isinstance(borrow, dict) and all(isinstance(row, dict) for row in borrow.values()):
                borrow_rows = tuple(
                    {
                        **row,
                        'active': row.get('active', True) is not False,
                        'host': str(row.get('host') or '').lower(),
                        'index': row.get('gpu_index', row.get('index')),
                        'uuid': row.get('gpu_uuid', row.get('uuid')),
                    }
                    for row in borrow.values()
                )
            else:
                return None
            return tuple(rows.values()) + borrow_rows
        except FileNotFoundError:
            if not os.getenv('GPU_SCHED_STATE'):
                return ()
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def _available(self, cards):
        reserved = self._reservations()
        if reserved is None:
            return []
        available = []
        for index, card in sorted(cards.items()):
            if index == self.index or not self._unreserved(card, reserved):
                continue
            if self.pending and index == self.pending[0]:
                available.append(index)
                continue
            try:
                os.close(self._lock(index))
            except OSError:
                continue
            available.append(index)
        return available

    def status(self, root_pid=None):
        with self.mutex:
            cards = card_inventory(root_pid) if self.index is not None else {}
            card = cards.get(self.index)
            return dict(gpu_index=self.index, gpu_foreign_used_mib=card.foreign_mib if card else None,
                        gpu_free_mib=card.free_mib if card else None,
                        gpu_contention=bool(card and (card.foreign_mib > CONTENDED_MIB or
                                                      card.free_mib < self._required_free_mib(card))),
                        available_free_gpus=self._available(cards) if card else [])

    def request(self, reason, root_pid=None):
        with self.mutex:
            if self.pending:
                return self._scheduled(self.pending[0])
            cards = card_inventory(root_pid) if self.index is not None else {}
            for index in self._available(cards) if self.index in cards else ():
                try:
                    fd = self._lock(index)
                except OSError:
                    continue
                if self._still_free(index, root_pid):
                    self.pending = index, fd, reason
                    return self._scheduled(index)
                os.close(fd)
            return dict(status='no_free_gpu', available_free_gpus=[])

    def _scheduled(self, index):
        return dict(status='switch_scheduled', old_gpu_index=self.index, new_gpu_index=index,
                    instruction='Save checkpoints to /work or /scratch and finish this response to resume immediately on the new GPU')

    def _still_free(self, index, root_pid=None):
        card = card_inventory(root_pid).get(index)
        reserved = self._reservations()
        return card is not None and reserved is not None and self._unreserved(card, reserved)

    def advance(self):
        """Call after the original sandbox has exited, while still holding both leases."""
        with self.mutex:
            if self.pending is None:
                return None
            index, fd, reason = self.pending
            self.pending = None
            old = self.index
            if not self._still_free(index):
                os.close(fd)
                return dict(status='replacement_busy', old_gpu_index=old, new_gpu_index=index, reason=reason)
            os.close(self.current)
            self.index, self.current = index, fd
            return dict(status='switched', old_gpu_index=old, new_gpu_index=index, reason=reason)
