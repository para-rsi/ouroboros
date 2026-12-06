#!/usr/bin/env python3
"""Build the GPU16 Gen2 development box and atomically publish a Docker archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile


REPO = Path(__file__).resolve().parents[1]
PYTHON = Path("/mnt/zt/local/runtimes/ml-py311/bin/python")
NODE = Path("/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node")
OUTPUT = Path("/mnt/zt/disk4/runtimes/gen2-images")
PROXY = "http://127.0.0.1:17891"
REGISTRY = "https://registry-1.docker.io/v2/library/ubuntu"
BASE_TAG = "gen2-jammy-base:22.04"
CUDA_SOURCE = Path("/usr/local/cuda-12.9")
CUDA_DEST = OUTPUT.parent / "gen2-cuda-12.9-devel"


def registry_get(url, *args):
    return subprocess.check_output([
        "curl", "-q", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
        "--proto-redir", "=https", "--retry", "2", "--max-time", "180",
        "--noproxy", "", "--proxy", PROXY, *args, url,
    ])


def image(name):
    try:
        return json.loads(subprocess.check_output(["docker", "image", "inspect", name],
                                                  stderr=subprocess.DEVNULL))[0]
    except subprocess.CalledProcessError:
        return None


def get_base(work):
    if platform.machine() != "x86_64":
        raise ValueError("the frozen GPU16 runtimes require x86_64")
    current = image(BASE_TAG)
    if current and current["Config"]["Labels"] and current["Config"]["Labels"].get("org.rsi.base.digest"):
        return current
    auth = json.loads(registry_get("https://auth.docker.io/token?service=registry.docker.io&scope=repository:library/ubuntu:pull"))
    header = "Authorization: Bearer " + auth["token"]
    # Read the bearer header from a private file so it is absent from process arguments.
    auth_path = work / "registry-header"
    auth_path.write_text(header + "\n")
    auth_path.chmod(0o600)
    accept = "-H", "Accept: application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json"

    def get(relative, *args):
        return registry_get(REGISTRY + relative, "-H", f"@{auth_path}", *args)

    index = json.loads(get("/manifests/22.04", *accept))
    digest = next(row["digest"] for row in index["manifests"]
                  if row["platform"] == {"architecture": "amd64", "os": "linux"})
    manifest_bytes = get(f"/manifests/{digest}", *accept)
    if "sha256:" + hashlib.sha256(manifest_bytes).hexdigest() != digest:
        raise ValueError("Ubuntu manifest digest mismatch")
    layers = json.loads(manifest_bytes)["layers"]
    if len(layers) != 1:
        raise ValueError("expected the official Ubuntu Jammy single rootfs layer")
    layer_digest = layers[0]["digest"]
    tarball = work / "rootfs.tar.gz"
    get(f"/blobs/{layer_digest}", "-o", str(tarball))
    with tarball.open("rb") as stream:
        if "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest() != layer_digest:
            raise ValueError("Ubuntu rootfs digest mismatch")
    subprocess.run(["docker", "import", "--change", f"LABEL org.rsi.base.digest={digest}",
                    str(tarball), BASE_TAG], check=True)
    return image(BASE_TAG)


def stage_cuda(source=CUDA_SOURCE, destination=CUDA_DEST):
    """Publish the relocatable 12.9 compiler, headers and cudart for workers with newer toolkits."""
    if destination.is_dir():
        if ((destination / "version.json").read_bytes() != (source / "version.json").read_bytes()
                or not (destination / "bin/nvcc").is_file()):
            raise ValueError("published CUDA devel differs from the GPU16 toolchain")
        return destination
    with tempfile.TemporaryDirectory(prefix=".gen2-cuda-", dir=destination.parent) as folder:
        staged = Path(folder) / "toolkit"
        bin_dir = staged / "bin"
        bin_dir.mkdir(parents=True)
        for name in ("nvcc", "nvcc.profile", "cudafe++", "ptxas", "fatbinary", "nvlink", "bin2c"):
            shutil.copy2(source / "bin" / name, bin_dir / name)
        shutil.copytree(source / "bin/crt", bin_dir / "crt", symlinks=True)
        shutil.copytree(source / "nvvm", staged / "nvvm", symlinks=True)
        target = Path("targets/x86_64-linux")
        shutil.copytree(source / target / "include", staged / target / "include", symlinks=True)
        library = staged / target / "lib"
        (library / "stubs").mkdir(parents=True)
        for file in (source / target / "lib").glob("libcudart*"):
            shutil.copy2(file, library / file.name, follow_symlinks=False)
        for name in ("libcudadevrt.a", "libculibos.a", "stubs/libcuda.so"):
            shutil.copy2(source / target / "lib" / name, library / name)
        for name in ("include", "lib64"):
            (staged / name).symlink_to(os.readlink(source / name))
        for name in ("EULA.txt", "version.json"):
            shutil.copy2(source / name, staged / name)
        staged.chmod(0o755)
        staged.replace(destination)
    return destination


def build(tag, output, *, build_only=False):
    if "gpu-016" not in platform.node() and platform.node().split(".")[0] not in {"gpu16", "gpu16-orca"}:
        raise ValueError("build and publication must run on GPU16")
    with tempfile.TemporaryDirectory(prefix="gen2-image-") as temp:
        work = Path(temp)
        base = get_base(work)
        context = work / "context"
        context.mkdir()
        for path in (REPO / "docker/gen2-dev").iterdir():
            shutil.copy2(path, context / path.name)
        for name in ("cli.py", "egress_shim.py"):
            shutil.copy2(REPO / "integrations/gen2_thin" / name, context / name)
        toolchain = PYTHON.resolve().parents[1]
        shutil.copytree(toolchain, context / "runtime" / toolchain.relative_to("/mnt/zt"), symlinks=True)
        node = context / "runtime" / NODE.relative_to("/mnt/zt")
        node.parent.mkdir(parents=True)
        shutil.copy2(NODE, node)
        command = ["docker", "build", "--pull=false", "--network=host", "--tag", tag,
                   "--build-arg", f"BASE={BASE_TAG}"]
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                    "NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
            if key.lower() in ("http_proxy", "https_proxy"):
                val = PROXY
            elif key.lower() == "no_proxy":
                val = "mirrors.aliyun.com,mirrors.tuna.tsinghua.edu.cn"
            else:
                val = ""
            command.extend(("--build-arg", f"{key}={val}"))
        subprocess.run([*command, str(context)], env={**os.environ, "DOCKER_BUILDKIT": "0"}, check=True)
    record = image(tag)
    if not 0 < record["Size"] <= 3 * 1024**3:
        raise ValueError(f"image is outside the 3 GiB size cap ({record['Size']} bytes)")
    manifest = {"tag": tag, "image_id": record["Id"], "repo_digests": record["RepoDigests"],
                "size_bytes": record["Size"], "base_id": base["Id"],
                "base_manifest_digest": base["Config"]["Labels"]["org.rsi.base.digest"],
                "python_toolchain": str(toolchain), "node": str(NODE),
                "worker_cuda_devel": str(stage_cuda())}
    if build_only:
        return manifest
    output.mkdir(parents=True, exist_ok=True)
    stem = tag.replace(":", "-").replace("/", "-") + "-" + record["Id"].split(":")[1][:12]
    archive = output / f"{stem}.tar.zst"
    receipt = output / f"{stem}.json"
    with tempfile.TemporaryDirectory(prefix=".gen2-image-", dir=output) as temp:
        staged = Path(temp) / archive.name
        with subprocess.Popen(["docker", "image", "save", tag], stdout=subprocess.PIPE) as producer:
            subprocess.run(["zstd", "-q", "-T2", "-o", str(staged)], stdin=producer.stdout, check=True)
            if producer.wait():
                raise RuntimeError("docker image save failed")
        with staged.open("rb") as data:
            manifest["archive_sha256"] = hashlib.file_digest(data, "sha256").hexdigest()
            os.fsync(data.fileno())
        manifest.update(archive=str(archive), archive_size_bytes=staged.stat().st_size)
        staged_receipt = Path(temp) / receipt.name
        staged_receipt.write_text(json.dumps(manifest, indent=2) + "\n")
        staged.replace(archive)
        staged_receipt.replace(receipt)
    return {**manifest, "manifest": str(receipt)}


def build_vllm(tag, base_image, *, proxy=PROXY):
    """Build a thin (~0.5 GB delta) Gen2 overlay locally on top of an existing cached vLLM image."""
    base = image(base_image)
    if not base:
        raise ValueError(f"cached vLLM base image not found locally: {base_image}")
    with tempfile.TemporaryDirectory(prefix="gen2-vllm-") as temp:
        context = Path(temp) / "context"
        context.mkdir()
        for path in (REPO / "docker/gen2-dev").iterdir():
            shutil.copy2(path, context / path.name)
        for name in ("cli.py", "egress_shim.py"):
            shutil.copy2(REPO / "integrations/gen2_thin" / name, context / name)
        node = context / "runtime" / NODE.relative_to("/mnt/zt")
        node.parent.mkdir(parents=True)
        shutil.copy2(NODE, node)
        command = [
            "docker", "build", "--pull=false", "--network=host",
            "-f", str(context / "Dockerfile.vllm"),
            "--tag", tag, "--build-arg", f"BASE={base_image}",
        ]
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                    "NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
            if proxy and key.lower() in ("http_proxy", "https_proxy"):
                val = proxy
            elif key.lower() == "no_proxy":
                val = "mirrors.aliyun.com,mirrors.tuna.tsinghua.edu.cn"
            else:
                val = ""
            command.extend(("--build-arg", f"{key}={val}"))
        subprocess.run([*command, str(context)], env={**os.environ, "DOCKER_BUILDKIT": "0"}, check=True)
    record = image(tag)
    delta = record["Size"] - base["Size"]
    if delta > 2 * 1024**3:
        raise ValueError(f"vLLM overlay delta exceeded 2 GiB cap ({delta} bytes)")
    return {
        "tag": tag,
        "profile": "vllm",
        "image_id": record["Id"],
        "base_image": base_image,
        "base_id": base["Id"],
        "base_size_bytes": base["Size"],
        "size_bytes": record["Size"],
        "delta_bytes": delta,
        "node": str(NODE),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("full", "vllm"), default="full")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--base", default=None, help="Cached base image for --profile vllm")
    parser.add_argument("--proxy", default=PROXY, help="Build proxy (empty string for direct domestic mirror)")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    if args.profile == "vllm":
        if not args.base:
            parser.error("--profile vllm requires --base <cached_vllm_image>")
        tag = args.tag or "gen2-dev:vllm"
        print(json.dumps(build_vllm(tag, args.base, proxy=args.proxy), indent=2))
    else:
        tag = args.tag or "gen2-dev:full"
        print(json.dumps(build(tag, args.output, build_only=args.build_only), indent=2))


if __name__ == "__main__":
    main()
