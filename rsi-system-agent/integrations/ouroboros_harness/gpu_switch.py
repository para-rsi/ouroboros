"""Local NVIDIA card inventory and shared scheduler constants."""
import csv, subprocess
from pathlib import Path
from integrations.ouroboros_core._gpu import CONTENDED_MIB, IDLE_MIB, LEASES, MIN_FREE_MIB, SCHEDULER, Card, TargetBusy
def _query(fields, kind):
    out = subprocess.check_output(['nvidia-smi', f'--query-{kind}={fields}', '--format=csv,noheader,nounits'], text=True, timeout=3, stderr=subprocess.DEVNULL)
    return list(csv.reader(out.splitlines(), skipinitialspace=True))
def sandbox_pids(root):
    pending, seen = [root] if root else [], set()
    while pending:
        if (pid := pending.pop()) not in seen:
            seen.add(pid)
            for ch in Path(f'/proc/{pid}/task').glob('*/children'):
                try:
                    pending.extend(map(int, ch.read_text().split()))
                except OSError:
                    pass
    return seen
def inventory(root_pid=None):
    owned, ext = sandbox_pids(root_pid), {}
    for pid, uuid, mib in _query('pid,gpu_uuid,used_memory', 'compute-apps'):
        if int(pid) not in owned:
            ext[uuid] = ext.get(uuid, 0) + (int(mib) if mib.isdecimal() else CONTENDED_MIB + 1)
    return {int(i): Card(int(i), u, m, int(t), int(f), ext.get(u, 0)) for i, u, m, t, f in _query('index,uuid,name,memory.total,memory.free', 'gpu')}
def card_inventory(root_pid=None):
    try:
        return inventory(root_pid)
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}
