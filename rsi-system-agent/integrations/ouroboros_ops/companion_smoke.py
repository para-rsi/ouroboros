"""Check access to staged companion assets inside the Type C smoke sandbox."""
import json, mmap, os, runpy, sys
from math import prod
from pathlib import Path
_BITS = {"F4": 4, "F6_E2M3": 6, "F6_E3M2": 6, "BOOL": 8, "I8": 8, "U8": 8, "F8_E4M3": 8, "F8_E5M2": 8, "F8_E8M0": 8, "F8_E4M3FNUZ": 8, "F8_E5M2FNUZ": 8, "I16": 16, "U16": 16, "F16": 16, "BF16": 16, "I32": 32, "U32": 32, "F32": 32, "I64": 64, "U64": 64, "F64": 64, "C64": 64}
def read_safetensors(path):
    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as w:
        hs = int.from_bytes(w[:8], "little")
        if not 0 < hs <= 100_000_000 or (ds := 8 + hs) > len(w):
            raise ValueError("invalid safetensors header")
        hdr, sz, rngs = json.loads(w[8:ds]), len(w) - ds, []
        for n, t in hdr.items():
            if n == "__metadata__":
                continue
            b, sh, (s, e) = _BITS.get(t.get("dtype")), t.get("shape"), t["data_offsets"]
            if b is None or not isinstance(sh, list) or not all(type(d) is int and d >= 0 for d in sh) or type(s) is not int or type(e) is not int or not 0 <= s <= e <= sz or prod(sh) * b != (e - s) * 8:
                raise ValueError("invalid safetensors tensor")
            rngs.append((s, e))
            if s < e:
                _ = (w[ds + s], w[ds + e - 1])
        pos = 0
        for s, e in sorted(rngs):
            if s != pos:
                raise ValueError("invalid safetensors layout")
            pos = e
        if not rngs or pos != sz:
            raise ValueError("missing safetensors layout")
def main():
    os.environ["RSI_MID_ASSET_ROOT"] = str(root := Path("/assets"))
    runpy.run_path("/asset-setup")
    files = tensors = 0
    for p in root.rglob("*"):
        if not p.is_file() or p.relative_to(root).as_posix() == "dataset-metadata.json":
            continue
        if not (alias := Path.cwd() / p.relative_to(root)).samefile(p):
            raise ValueError("companion asset mapping mismatch")
        if p.suffix.lower() == ".safetensors":
            read_safetensors(alias)
            tensors += 1
        else:
            alias.open("rb").read(1)
        files += 1
    if not files:
        raise ValueError("missing companion files")
    print("RSI_COMPANION_SMOKE " + json.dumps({"readable_files": files, "mapped_safetensors": tensors}), flush=True)
    sys.argv[0] = "/smoke"
    runpy.run_path("/smoke", run_name="__main__")
if __name__ == "__main__":
    main()
