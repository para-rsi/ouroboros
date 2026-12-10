"""Check access to staged companion assets inside the Type C smoke sandbox."""

import json
from math import prod
import mmap
import os
from pathlib import Path
import runpy
import sys


_DTYPE_BITS = {
    "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6,
    "BOOL": 8, "I8": 8, "U8": 8,
    "F8_E4M3": 8, "F8_E5M2": 8, "F8_E8M0": 8, "F8_E4M3FNUZ": 8, "F8_E5M2FNUZ": 8,
    "I16": 16, "U16": 16, "F16": 16, "BF16": 16,
    "I32": 32, "U32": 32, "F32": 32,
    "I64": 64, "U64": 64, "F64": 64, "C64": 64,
}


def read_safetensors(path):
    # Map the submitted file through its working-directory alias. Check the header
    # and touch tensor data without copying the model into the smoke process.
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as weights:
        header_size = int.from_bytes(weights[:8], "little")
        data_start = 8 + header_size
        if not 0 < header_size <= 100_000_000 or data_start > len(weights):
            raise ValueError("invalid safetensors header size")
        header = json.loads(weights[8:data_start])
        size = len(weights) - data_start
        ranges = []
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            dtype = tensor.get("dtype")
            bits_per_element = _DTYPE_BITS.get(dtype) if isinstance(dtype, str) else None
            shape = tensor.get("shape")
            if bits_per_element is None or not isinstance(shape, list) or not all(
                type(dimension) is int and dimension >= 0 for dimension in shape
            ):
                raise ValueError("invalid safetensors dtype or shape")
            start, stop = tensor["data_offsets"]
            if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= size:
                raise ValueError("invalid safetensors data offsets")
            if prod(shape) * bits_per_element != (stop - start) * 8:
                raise ValueError("safetensors data size does not match dtype and shape")
            ranges.append((start, stop))
            if start < stop:
                weights[data_start + start]
                weights[data_start + stop - 1]
        position = 0
        for start, stop in sorted(ranges):
            if start != position:
                raise ValueError("invalid safetensors data layout")
            position = stop
        if not ranges or position != size:
            raise ValueError("missing safetensors data layout")


def main():
    root = Path("/assets")
    os.environ["RSI_MID_ASSET_ROOT"] = str(root)
    runpy.run_path("/asset-setup")
    files = tensors = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.relative_to(root).as_posix() == "dataset-metadata.json":
            continue
        alias = Path.cwd() / path.relative_to(root)
        if not alias.samefile(path):
            raise ValueError("companion asset mapping differs from the mounted file")
        if path.suffix.lower() == ".safetensors":
            read_safetensors(alias)
            tensors += 1
        else:
            with alias.open("rb") as stream:
                stream.read(1)
        files += 1
    if not files:
        raise ValueError("missing companion files")
    print("RSI_COMPANION_SMOKE " + json.dumps({"readable_files": files, "mapped_safetensors": tensors}), flush=True)
    sys.argv[0] = "/smoke"
    runpy.run_path("/smoke", run_name="__main__")


if __name__ == "__main__":
    main()
