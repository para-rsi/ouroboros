"""Extra pip package auto-freeze (/work/.gen2/extra-requirements.txt) & REPRODUCE_SHELL.sh generator."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

BASE_SKIP_NAMES = frozenset({"pip", "setuptools", "wheel", "distribute", "pkg-resources"})
EXTRA_REQ_REL = Path(".gen2/extra-requirements.txt")


def _norm_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", str(name or "").strip()).lower()


def _is_local_editable(dist: importlib.metadata.Distribution) -> bool:
    try:
        raw = dist.read_text("direct_url.json")
    except OSError:
        return False
    if not raw:
        return False
    try:
        doc = json.loads(raw)
    except ValueError:
        return False
    if not isinstance(doc, dict):
        return False
    dir_info = doc.get("dir_info")
    url = str(doc.get("url") or "")
    if isinstance(dir_info, dict) and dir_info.get("editable") is True:
        return True
    if url.startswith("file://") and ("/scratch/" in url or "/tmp/" in url):
        return True
    return False


def _scan_site_packages(paths: list[Path]) -> dict[str, tuple[str, str, bool]]:
    found: dict[str, tuple[str, str, bool]] = {}
    valid_paths = [str(p) for p in paths if Path(p).is_dir()]
    if not valid_paths:
        return found
    for dist in importlib.metadata.distributions(path=valid_paths):
        name = dist.metadata.get("Name") if dist.metadata else None
        version = dist.version
        if not name or not version:
            continue
        norm = _norm_pkg(name)
        found[norm] = (str(name).strip(), str(version).strip(), _is_local_editable(dist))
    return found


def compute_extra_requirements(venv_site_dirs: list[Path], base_site_dirs: list[Path]) -> list[str]:
    """Return sorted deterministic pkg==version lines installed in venv beyond base runtime."""
    base = _scan_site_packages(base_site_dirs)
    venv = _scan_site_packages(venv_site_dirs)
    lines = []
    for norm, (orig_name, version, is_editable) in sorted(venv.items()):
        if norm in BASE_SKIP_NAMES:
            continue
        if is_editable:
            continue
        base_entry = base.get(norm)
        if base_entry is not None and base_entry[1] == version:
            continue
        lines.append(f"{orig_name}=={version}")
    return lines


def write_extra_requirements(work_dir: Path, lines: list[str]) -> Path:
    dest = Path(work_dir) / EXTRA_REQ_REL
    dest.parent.mkdir(parents=True, exist_ok=True)
    header = "# Auto-frozen extra packages installed in /scratch/venv beyond base runtime\n"
    body = header + ("".join(f"{line}\n" for line in lines))
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=dest.parent, prefix=".extra-req-", delete=False) as fh:
        tmp = Path(fh.name)
        try:
            fh.write(body)
            fh.flush()
            fh.close()
            tmp.chmod(0o644)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    return dest


CONTAINER_FREEZE_PY = r"""
import importlib.metadata, json, pathlib, re, sys, sysconfig
skip = {"pip", "setuptools", "wheel", "distribute", "pkg-resources"}
def norm(n): return re.sub(r"[-_.]+", "-", str(n or "").strip()).lower()
def is_local_editable(d):
    try: raw = d.read_text("direct_url.json")
    except OSError: return False
    if not raw: return False
    try: doc = json.loads(raw)
    except ValueError: return False
    if not isinstance(doc, dict): return False
    di = doc.get("dir_info")
    url = str(doc.get("url") or "")
    if isinstance(di, dict) and di.get("editable") is True: return True
    if url.startswith("file://") and ("/scratch/" in url or "/tmp/" in url): return True
    return False
def scan(dirs):
    out = {}
    valid = [str(p) for p in dirs if pathlib.Path(p).is_dir()]
    if not valid: return out
    for d in importlib.metadata.distributions(path=valid):
        name = d.metadata.get("Name") if d.metadata else None
        ver = d.version
        if name and ver:
            out[norm(name)] = (str(name).strip(), str(ver).strip(), is_local_editable(d))
    return out
venv_dirs = [p for p in [pathlib.Path(sysconfig.get_path("purelib")), pathlib.Path(sysconfig.get_path("platlib"))] if p.is_dir()]
base_dirs = []
for root in (pathlib.Path("/python-env"), pathlib.Path("/opt/ml-runtime")):
    if root.is_dir():
        base_dirs.extend(root.glob("lib/python*/site-packages"))
base = scan(base_dirs)
venv = scan(venv_dirs)
lines = []
for k, (name, ver, ed) in sorted(venv.items()):
    if k in skip or ed: continue
    if k in base and base[k][1] == ver: continue
    lines.append(f"{name}=={ver}")
dest = pathlib.Path("/work/.gen2/extra-requirements.txt")
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text("# Auto-frozen extra packages installed in /scratch/venv beyond base runtime\n" + "".join(l + "\n" for l in lines), encoding="utf-8")
print(json.dumps({"ok": True, "path": str(dest), "count": len(lines), "packages": lines}))
""".strip()


def freeze_in_container(docker, container: str) -> dict | None:
    """Best-effort freeze of extra packages from /scratch/venv inside a running container."""
    if not container:
        return None
    py_cmd = "if [ -x /scratch/venv/bin/python ]; then /scratch/venv/bin/python -c " + shlex.quote(CONTAINER_FREEZE_PY) + "; fi"
    try:
        res = docker.read(("docker", "exec", container, "sh", "-c", py_cmd), timeout=15)
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def write_reproduce_shell(
    run_dir: Path,
    *,
    run_id: str,
    host: str,
    image: str,
    python_env: Path | str,
    work_dir: Path,
    trajectory_dir: Path,
    uid: int,
    gid: int,
    image_profile: str = "full",
    public_mounts: dict[str, Path] | None = None,
    assets: dict[str, Path] | None = None,
    snapshot_sha: str | None = None,
    snapshot_path: str | None = None,
    best_candidate: dict | None = None,
    cuda_source: Path | str | None = "/usr/local/cuda-12.9",
) -> Path:
    """Generate an executable one-command owner takeover shell (<run_dir>/REPRODUCE_SHELL.sh)."""
    run_dir = Path(run_dir)
    script_path = run_dir / "REPRODUCE_SHELL.sh"
    public_mounts = public_mounts or {}
    assets = assets or {}
    best_str = "none yet"
    if isinstance(best_candidate, dict) and best_candidate.get("id"):
        best_str = f"{best_candidate['id']} (dev_score={best_candidate.get('dev_score')})"

    ro_mounts: list[tuple[str, str]] = []
    if image_profile != "vllm":
        ro_mounts.append((str(python_env), "/python-env"))
    for target, src in sorted({**public_mounts, **assets}.items()):
        ro_mounts.append((str(src), str(target)))

    ro_lines = []
    for src, target in ro_mounts:
        ro_lines.append(
            f'if [ -e {shlex.quote(src)} ]; then '
            f'MOUNTS+=(--mount "type=bind,source={src},target={target},readonly"); fi'
        )
    ro_block = "\n".join(ro_lines)

    content = f"""#!/usr/bin/env bash
# ==============================================================================
# Gen 2 One-Command Owner Takeover Shell
# ------------------------------------------------------------------------------
# run_id:          {run_id}
# host:            {host}
# image:           {image} (profile={image_profile})
# ml_runtime_path: {python_env}
# host_snapshot:   sha={snapshot_sha or 'live'} path={snapshot_path or 'none'}
# work_dir:        {work_dir}
# trajectory_dir:  {trajectory_dir}
# best_candidate:  {best_str}
# ==============================================================================
# Usage:
#   ./REPRODUCE_SHELL.sh                       # Interactive CPU-safe shell in /work
#   ./REPRODUCE_SHELL.sh --gpu 6               # Attach specific GPU index or UUID
#   ./REPRODUCE_SHELL.sh --cmd "python -V"     # Non-interactive command execution
# ==============================================================================
set -euo pipefail

IMAGE={shlex.quote(str(image))}
IMAGE_PROFILE={shlex.quote(str(image_profile))}
WORK_DIR={shlex.quote(str(work_dir))}
CUDA_SRC={shlex.quote(str(cuda_source or '/usr/local/cuda-12.9'))}
UID_GID={shlex.quote(f'{uid}:{gid}')}

GPU_SPEC=""
CMD_STR=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --gpu)
            shift
            GPU_SPEC="${{1:-}}"
            if [ -z "$GPU_SPEC" ]; then
                echo "REPRODUCE_SHELL.sh: --gpu requires an index or GPU UUID" >&2
                exit 2
            fi
            ;;
        --cmd)
            shift
            CMD_STR="${{1:-}}"
            if [ -z "$CMD_STR" ]; then
                echo "REPRODUCE_SHELL.sh: --cmd requires a command string" >&2
                exit 2
            fi
            ;;
        -h|--help)
            sed -n '2,19p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
    shift
done

SCRATCH_DIR="$(mktemp -d "${{TMPDIR:-/tmp}}/gen2-repro-{run_id[:20]}.XXXXXX")"
cleanup() {{
    rm -rf -- "$SCRATCH_DIR"
}}
trap cleanup EXIT
mkdir -p "$SCRATCH_DIR/tmp" "$SCRATCH_DIR/var-tmp"

MOUNTS=(
    --mount "type=bind,source=$WORK_DIR,target=/work"
    --mount "type=bind,source=$SCRATCH_DIR,target=/scratch"
    --mount "type=bind,source=$SCRATCH_DIR/tmp,target=/tmp"
    --mount "type=bind,source=$SCRATCH_DIR/var-tmp,target=/var/tmp"
)
{ro_block}

GPU_ARGS=()
if [ -n "$GPU_SPEC" ]; then
    GPU_ARGS+=(--runtime=nvidia --gpus "device=$GPU_SPEC" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
    if [ "$IMAGE_PROFILE" != "vllm" ] && [ -x "$CUDA_SRC/bin/nvcc" ]; then
        MOUNTS+=(--mount "type=bind,source=$CUDA_SRC,target=/usr/local/cuda-12.9,readonly")
    fi
fi

TTY_ARGS=(-i)
if [ -z "$CMD_STR" ] && [ -t 0 ] && [ -t 1 ]; then
    TTY_ARGS=(-it)
fi

DOCKER_ARGS=(
    run --rm "${{TTY_ARGS[@]}}"
    --network=none
    --user "$UID_GID"
    --read-only
    --init
    -e USER=agent -e LOGNAME=agent
    -e "GEN2_IMAGE_PROFILE=$IMAGE_PROFILE"
    -w /work
    "${{GPU_ARGS[@]}}"
    "${{MOUNTS[@]}}"
    "$IMAGE"
)

if [ -n "$CMD_STR" ]; then
    exec docker "${{DOCKER_ARGS[@]}}" /bin/bash -lc "$CMD_STR"
else
    exec docker "${{DOCKER_ARGS[@]}}" /bin/bash -l
fi
"""
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, prefix=".repro-", delete=False) as fh:
        tmp = Path(fh.name)
        try:
            fh.write(content)
            fh.flush()
            fh.close()
            tmp.chmod(0o755)
            tmp.replace(script_path)
        finally:
            tmp.unlink(missing_ok=True)
    return script_path
