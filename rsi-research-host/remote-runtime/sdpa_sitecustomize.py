"""GPU52 scientific profile: retain SDPA without its failing cuDNN backend.

Deployed as sitecustomize.py only in the task's scientific PYTHONPATH. The
existing H100/Torch 2.11 profile fails Qwen vision attention plan creation;
Flash/memory-efficient/math SDPA remain available. No shared environment is
modified, and no application service is restarted.
"""
import torch

torch.backends.cuda.enable_cudnn_sdp(False)
