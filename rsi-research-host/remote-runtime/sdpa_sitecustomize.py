"""GPU52 scientific profile: retain SDPA without its failing cuDNN backend and deprioritize NFS sys.path entries.

Deployed as sitecustomize.py only in the task's scientific PYTHONPATH. The
existing H100/Torch 2.11 profile fails Qwen vision attention plan creation;
Flash/memory-efficient/math SDPA remain available. Also preserves NFS
deprioritization across /mnt/disk{2,3} and /mnt/zt/disk{2,3,4} so shadowing
runtime sitecustomize.py does not regress import latency.
"""
import os
import sys

_NFS_PREFIXES = ("/mnt/disk3", "/mnt/disk2", "/mnt/zt/disk3", "/mnt/zt/disk2", "/mnt/zt/disk4")


def _is_nfs_cwd():
    try:
        return os.getcwd().startswith(_NFS_PREFIXES)
    except OSError:
        return False


def _deprioritize_nfs():
    if not sys.path:
        return
    nfs_cwd = _is_nfs_cwd()
    first = sys.path[0]
    if not (first.startswith(_NFS_PREFIXES) or (first == "" and nfs_cwd)):
        return
    local_p, nfs_p = [], []
    for p in sys.path:
        if p.startswith(_NFS_PREFIXES) or (p == "" and nfs_cwd):
            nfs_p.append(p)
        else:
            local_p.append(p)
    if nfs_p:
        sys.path[:] = local_p + nfs_p


class _DeferNFSPath:
    def find_spec(self, fullname, path=None, target=None):
        _deprioritize_nfs()
        return None


_deprioritize_nfs()
sys.meta_path.insert(0, _DeferNFSPath())

import torch

torch.backends.cuda.enable_cudnn_sdp(False)
