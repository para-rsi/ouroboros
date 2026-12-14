"""Shared storage constants, host naming, and sandbox GPU passthrough policy."""
from dataclasses import dataclass
from pathlib import Path
import re
import socket

DISK4 = Path('/mnt/zt/disk4')
DISK4_ALIAS = Path('/mnt/disk4/zengzhitao')
HOST_ALIASES = {'m7-model-gpu16': 'gpu224'}


def current_host():
    hostname = socket.gethostname().split('.')[0].lower()
    if hostname in HOST_ALIASES:
        return HOST_ALIASES[hostname]
    match = re.search(r'(?:^|-)gpu-?0*(\d+)$', hostname)
    return f'gpu{int(match[1]):02d}' if match else hostname


@dataclass(frozen=True)
class GpuPolicy:
    policy: str = 'cpu_only'
    index: int | None = None
    cuda_root: Path | None = None

    def __post_init__(self):
        if self.policy == 'cpu_only' and self.index is None and self.cuda_root is None:
            return
        if self.policy != 'single_gpu_passthrough' or type(self.index) is not int or self.index < 0:
            raise ValueError('single_gpu_passthrough requires one non-negative physical GPU index')

    def devices(self, dev=Path('/dev')):
        if self.policy == 'cpu_only':
            return ()
        required = tuple(dev / name for name in (f'nvidia{self.index}', 'nvidiactl', 'nvidia-uvm'))
        optional = (*sorted(dev.glob('nvidia-uvm*')), dev / 'nvidia-modeset')
        if not all(path.is_char_device() for path in required):
            raise ValueError('selected NVIDIA device, control device, or UVM device is unavailable')
        return (*required, *(path for path in optional if path not in required and path.is_char_device()))
