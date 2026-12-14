"""Observe local NVIDIA card inventory and shared scheduler constants."""
import csv
from pathlib import Path
import subprocess

from integrations.gen2_thin._gpu import (
    CONTENDED_MIB,
    IDLE_MIB,
    LEASES,
    MIN_FREE_MIB,
    SCHEDULER,
    Card,
    TargetBusy,
)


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
