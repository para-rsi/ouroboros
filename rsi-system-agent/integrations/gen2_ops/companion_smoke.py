"""Check access to staged companion assets inside the Type C smoke sandbox."""

import json
import mmap
import os
from pathlib import Path
import runpy
import sys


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
            start, stop = tensor["data_offsets"]
            if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= size:
                raise ValueError("invalid safetensors data offsets")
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
