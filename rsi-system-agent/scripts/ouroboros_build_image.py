#!/usr/bin/env python3
"""Build the GPU16 Gen2 development box and atomically publish a Docker archive."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, shutil, subprocess, tempfile
from contextlib import suppress
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
PYTHON, NODE, OUTPUT = Path("/mnt/zt/local/runtimes/ml-py311/bin/python"), Path("/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node"), Path("/mnt/zt/disk4/runtimes/gen2-images")
PROXY, REGISTRY, BASE_TAG = "http://127.0.0.1:17891", "https://registry-1.docker.io/v2/library/ubuntu", "gen2-jammy-base:22.04"
CUDA_SOURCE, CUDA_DEST = Path("/usr/local/cuda-12.9"), OUTPUT.parent / "gen2-cuda-12.9-devel"
_ACC = ("-H", "Accept: application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json")
registry_get = lambda url, *args: subprocess.check_output(["curl", "-q", "--fail", "--silent", "--show-error", "--location", "--proto", "=https", "--proto-redir", "=https", "--retry", "2", "--max-time", "180", "--noproxy", "", "--proxy", PROXY, *args, url])
def image(name):
    with suppress(subprocess.CalledProcessError):
        return json.loads(subprocess.check_output(["docker", "image", "inspect", name], stderr=subprocess.DEVNULL))[0]
def get_base(work):
    if platform.machine() != "x86_64":
        raise ValueError("frozen GPU16 runtimes require x86_64")
    if (cur := image(BASE_TAG)) and (cur["Config"]["Labels"] or {}).get("org.rsi.base.digest"):
        return cur
    tok, ap = json.loads(registry_get("https://auth.docker.io/token?service=registry.docker.io&scope=repository:library/ubuntu:pull"))["token"], work / "registry-header"
    ap.write_text("Authorization: Bearer " + tok + "\n")
    ap.chmod(0o600)
    get = lambda rel, *a: registry_get(REGISTRY + rel, "-H", f"@{ap}", *a)
    dig = next(r["digest"] for r in json.loads(get("/manifests/22.04", *_ACC))["manifests"] if r["platform"] == {"architecture": "amd64", "os": "linux"})
    mb = get(f"/manifests/{dig}", *_ACC)
    layers = json.loads(mb)["layers"]
    if "sha256:" + hashlib.sha256(mb).hexdigest() != dig or len(layers) != 1:
        raise ValueError("Ubuntu manifest digest mismatch")
    get(f"/blobs/{layers[0]['digest']}", "-o", str(tb := work / "rootfs.tar.gz"))
    if "sha256:" + hashlib.file_digest(tb.open("rb"), "sha256").hexdigest() != layers[0]["digest"]:
        raise ValueError("Ubuntu rootfs digest mismatch")
    subprocess.run(["docker", "import", "--change", f"LABEL org.rsi.base.digest={dig}", str(tb), BASE_TAG], check=True)
    return image(BASE_TAG)
def stage_cuda(source=CUDA_SOURCE, destination=CUDA_DEST):
    if destination.is_dir():
        if (destination / "version.json").read_bytes() != (source / "version.json").read_bytes() or not (destination / "bin/nvcc").is_file():
            raise ValueError("published CUDA devel differs from GPU16 toolchain")
        return destination
    with tempfile.TemporaryDirectory(prefix=".gen2-cuda-", dir=destination.parent) as folder:
        st, lib = Path(folder) / "toolkit", Path(folder) / "toolkit/targets/x86_64-linux/lib"
        [d.mkdir(parents=True) for d in (st / "bin", lib / "stubs")]
        [shutil.copytree(source / rel, st / rel, symlinks=True) for rel in ("bin/crt", "nvvm", "targets/x86_64-linux/include")]
        [shutil.copy2(src, dst, follow_symlinks=flw) for src, dst, flw in [*((source / "bin" / n, st / "bin" / n, True) for n in ("nvcc", "nvcc.profile", "cudafe++", "ptxas", "fatbinary", "nvlink", "bin2c")), *((f, lib / f.name, False) for f in (source / "targets/x86_64-linux/lib").glob("libcudart*")), *((source / "targets/x86_64-linux/lib" / n, lib / n, True) for n in ("libcudadevrt.a", "libculibos.a", "stubs/libcuda.so")), *((source / n, st / n, True) for n in ("EULA.txt", "version.json"))]]
        [(st / n).symlink_to(os.readlink(source / n)) for n in ("include", "lib64")]
        st.chmod(0o755)
        st.replace(destination)
    return destination
def _docker_build(ctx, tag, base_arg, *, df=None, proxy=PROXY):
    [shutil.copy2(p, ctx / p.name) for p in (*(REPO / "docker/gen2-dev").iterdir(), REPO / "integrations/gen2_thin/cli.py", REPO / "integrations/gen2_thin/egress_shim.py")]
    (nd := ctx / "runtime" / NODE.relative_to("/mnt/zt")).parent.mkdir(parents=True)
    shutil.copy2(NODE, nd)
    bargs = [x for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy") for x in ("--build-arg", f"{k}={proxy if proxy and k.lower() in ('http_proxy', 'https_proxy') else ('mirrors.aliyun.com,mirrors.tuna.tsinghua.edu.cn' if k.lower() == 'no_proxy' else '')}")]
    subprocess.run(["docker", "build", "--pull=false", "--network=host", *(["-f", str(df)] if df else []), "--tag", tag, "--build-arg", f"BASE={base_arg}", *bargs, str(ctx)], env={**os.environ, "DOCKER_BUILDKIT": "0"}, check=True)
def build(tag, output, *, build_only=False):
    if "gpu-016" not in platform.node() and platform.node().split(".")[0] not in {"gpu16", "gpu16-orca"}:
        raise ValueError("build must run on GPU16")
    with tempfile.TemporaryDirectory(prefix="gen2-image-") as temp:
        base, ctx, tc = get_base(Path(temp)), Path(temp) / "context", PYTHON.resolve().parents[1]
        shutil.copytree(tc, ctx / "runtime" / tc.relative_to("/mnt/zt"), symlinks=True)
        _docker_build(ctx, tag, BASE_TAG)
    if not 0 < (rec := image(tag))["Size"] <= 3 * 1024**3:
        raise ValueError(f"image exceeds 3 GiB cap ({rec['Size']})")
    man = {"tag": tag, "image_id": rec["Id"], "repo_digests": rec["RepoDigests"], "size_bytes": rec["Size"], "base_id": base["Id"], "base_manifest_digest": base["Config"]["Labels"]["org.rsi.base.digest"], "python_toolchain": str(tc), "node": str(NODE), "worker_cuda_devel": str(stage_cuda())}
    if build_only:
        return man
    output.mkdir(parents=True, exist_ok=True)
    stem = tag.replace(":", "-").replace("/", "-") + "-" + rec["Id"].split(":")[1][:12]
    arc, rcpt = output / f"{stem}.tar.zst", output / f"{stem}.json"
    with tempfile.TemporaryDirectory(prefix=".gen2-image-", dir=output) as temp:
        st, sr = Path(temp) / arc.name, Path(temp) / rcpt.name
        with subprocess.Popen(["docker", "image", "save", tag], stdout=subprocess.PIPE) as prod:
            subprocess.run(["zstd", "-q", "-T2", "-o", str(st)], stdin=prod.stdout, check=True)
            if prod.wait():
                raise RuntimeError("docker image save failed")
        with st.open("rb") as f:
            man.update(archive_sha256=hashlib.file_digest(f, "sha256").hexdigest(), archive=str(arc), archive_size_bytes=st.stat().st_size)
            os.fsync(f.fileno())
        sr.write_text(json.dumps(man, indent=2) + "\n")
        st.replace(arc), sr.replace(rcpt)
    return {**man, "manifest": str(rcpt)}
def build_vllm(tag, base_image, *, proxy=PROXY):
    if not (base := image(base_image)):
        raise ValueError(f"cached vLLM base image not found: {base_image}")
    with tempfile.TemporaryDirectory(prefix="gen2-vllm-") as temp:
        (ctx := Path(temp) / "context").mkdir()
        _docker_build(ctx, tag, base_image, df=ctx / "Dockerfile.vllm", proxy=proxy)
    if (rec := image(tag))["Size"] - base["Size"] > 2 * 1024**3:
        raise ValueError("vLLM overlay delta exceeded 2 GiB cap")
    return {"tag": tag, "profile": "vllm", "image_id": rec["Id"], "base_image": base_image, "base_id": base["Id"], "base_size_bytes": base["Size"], "size_bytes": rec["Size"], "delta_bytes": rec["Size"] - base["Size"], "node": str(NODE)}
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    [ap.add_argument(f, **kw) for f, kw in (("--profile", {"choices": ("full", "vllm"), "default": "full"}), ("--tag", {"default": None}), ("--base", {"default": None}), ("--proxy", {"default": PROXY}), ("--output", {"type": Path, "default": OUTPUT}), ("--build-only", {"action": "store_true"}))]
    a = ap.parse_args()
    a.profile == "vllm" and not a.base and ap.error("--profile vllm requires --base")
    print(json.dumps(build_vllm(a.tag or "gen2-dev:vllm", a.base, proxy=a.proxy) if a.profile == "vllm" else build(a.tag or "gen2-dev:full", a.output, build_only=a.build_only), indent=2))
if __name__ == "__main__":
    main()
