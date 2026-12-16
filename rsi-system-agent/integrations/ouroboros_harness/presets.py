"""Storage constants, host naming, and GPU passthrough policy."""
from pathlib import Path
import socket
from integrations.ouroboros_core._control_plane import current_host
from integrations.ouroboros_core.boundary import DISK4
DISK4_ALIAS, HOST_ALIASES = Path('/mnt/disk4/zengzhitao'), {'m7-model-gpu16': 'gpu224'}
class GpuPolicy:
    def __init__(self, policy='cpu_only', index=None, cuda_root=None):
        self.policy, self.index, self.cuda_root = policy, index, cuda_root
        if not (policy == 'cpu_only' and index is None and cuda_root is None):
            if policy != 'single_gpu_passthrough' or type(index) is not int or index < 0:
                raise ValueError('single_gpu_passthrough requires one non-negative physical GPU index')
    def devices(self, dev=Path('/dev')):
        if self.policy == 'cpu_only':
            return ()
        req = tuple(dev / n for n in (f'nvidia{self.index}', 'nvidiactl', 'nvidia-uvm'))
        opt = (*sorted(dev.glob('nvidia-uvm*')), dev / 'nvidia-modeset')
        if not all(p.is_char_device() for p in req):
            raise ValueError('selected NVIDIA device, control device, or UVM device is unavailable')
        return (*req, *(p for p in opt if p not in req and p.is_char_device()))
