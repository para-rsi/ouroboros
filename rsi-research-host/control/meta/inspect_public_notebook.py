#!/usr/bin/env python3
"""Extract the runtime/asset requirements of a public Kaggle notebook.

Reads a .ipynb and reports model/dataset mounts, quantization, device_map,
max_memory, GPU mentions and whether the notebook assumes Internet off.
Use the output to fill control/SCORING_ENV.json and to decide which assets the
host must stage before a reproduction run.
"""
import json
import re
import sys
from pathlib import Path


def inspect(path):
    nb = json.loads(Path(path).read_text())
    text = "\n".join("".join(cell.get("source", [])) for cell in nb.get("cells", []))
    models = sorted(set(re.findall(r"/kaggle/input/models/[^\s'\"`)]+", text)))
    datasets = sorted(set(re.findall(r"/kaggle/input/datasets/[^\s'\"`)]+", text)))
    max_memory = sorted(set(re.findall(r"['\"]max_memory['\"]\s*[:=]\s*\{[^}]+\}", text)))
    device_map = sorted(set(re.findall(r"device_map\s*=\s*['\"]([^'\"]+)", text)))
    gpu_mentions = sorted(set(re.findall(r"(T4 x2|T4|L4|RTX Pro 6000|A100|H100|V100)", text)))
    return {
        "path": str(path),
        "model_refs": models[:30],
        "dataset_refs": datasets[:30],
        "load_in_4bit": "load_in_4bit" in text,
        "load_in_8bit": "load_in_8bit" in text,
        "device_map_values": device_map,
        "max_memory": max_memory[:10],
        "gpu_mentions": gpu_mentions,
        "mentions_nvidia_smi": "nvidia-smi" in text,
        "assumes_internet_off": bool(re.search(r"internet off|internet_off|enable_internet.?[:=].?false", text, re.I)),
        "mentions_two_gpus": bool(re.search(r"two gpus|t4 x2|device_count\(\)\s*==\s*2", text, re.I)),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: inspect_public_notebook.py notebook.ipynb [more...]")
    print(json.dumps([inspect(p) for p in sys.argv[1:]], ensure_ascii=False, indent=1))
