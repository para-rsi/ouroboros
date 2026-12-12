"""Trusted Docker operations and the run's only writable bind mounts."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from ._control_plane import DEFAULT_STANDBY_ROOT, is_standby_control_plane, reject_gpu16_nfs_on_standby
from ._errors import PreflightBlocked
from ._gpu import Card, current_host
from ._host import mask_sensitive_paths, redact_text

from .boundary import CATALOG, CUDA, DISK4, PI, PYTHON_ENV, PYTHON_ENV_FULL, SHARED_CUDA, is_gpu16_nfs_path, mount_arg

DEFAULT_IMAGE = "gen2-dev:full"
VLLM_IMAGE = "gen2-dev:vllm"
IMAGE_PROFILES = {"full": DEFAULT_IMAGE, "vllm": VLLM_IMAGE}
TASK_RUNTIME_MOUNT = "/inputs/task-runtime"
TASK_RUNTIME_SITE = TASK_RUNTIME_MOUNT + "/site"
FULL_ID = re.compile(r"[0-9a-f]{64}")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _sanitize_docker_output(value: object, *, max_len: int = 400) -> str:
    if value is None:
        return ""
    text = value.decode("utf-8", errors="replace") if isinstance(value, (bytes, bytearray)) else str(value)
    text = _CTRL_RE.sub(" ", _ANSI_RE.sub(" ", text))
    text = mask_sensitive_paths(text)
    return redact_text(text, max_len=max_len)


@dataclass(frozen=True)
class Limits:
    cpus: int = 16
    memory_gib: int = 64
    shm_gib: int = 16
    pids: int = 1024

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in vars(self).values()) or self.shm_gib > self.memory_gib:
            raise ValueError("invalid Docker resource limits")


class Docker:
    def __init__(self, image, *, ssh=(), cuda_source=None, python_env=None, image_profile="full", cli_source=None):
        self.cli_source = Path(cli_source) if cli_source else None
        if image_profile not in IMAGE_PROFILES:
            raise ValueError(f"unsupported image profile: {image_profile}")
        self.image, self.ssh = image, tuple(ssh)
        self.cuda_source = cuda_source
        self.python_env = Path(python_env) if python_env is not None else None
        self.image_profile = image_profile
        self._user = None
        self._resolved_python_env = None
        self._resolved_cuda_source = None
        self._supports_bind_recursive = None

    def supports_bind_recursive(self):
        """Docker >=25 supports bind-recursive=readonly; older daemons (e.g. 24.0.4 on gpu224) reject it."""
        if self._supports_bind_recursive is not None:
            return self._supports_bind_recursive
        if not self.ssh:
            self._supports_bind_recursive = True
            return True
        res = self.read(("docker", "version", "--format", "{{.Server.Version}}"), timeout=8)
        if res.returncode == 0 and res.stdout.strip():
            major_s = res.stdout.strip().split(".", 1)[0]
            if major_s.isdecimal():
                self._supports_bind_recursive = int(major_s) >= 25
                return self._supports_bind_recursive
        self._supports_bind_recursive = True
        return True

    def resolve_cuda_source(self):
        if self.cuda_source is not None:
            chosen = Path(self.cuda_source)
            reject_gpu16_nfs_on_standby(chosen, label="cuda_source")
            return chosen
        if self._resolved_cuda_source is not None:
            return self._resolved_cuda_source
        has_local = (
            (CUDA / "bin/nvcc").is_file() and os.access(CUDA / "bin/nvcc", os.X_OK)
            if not self.ssh
            else self.read(("test", "-x", str(CUDA / "bin/nvcc"))).returncode == 0
        )
        if not has_local and is_standby_control_plane():
            raise PreflightBlocked(f"standby_nfs_path_forbidden:cuda_source:{SHARED_CUDA}")
        self._resolved_cuda_source = CUDA if has_local else SHARED_CUDA
        return self._resolved_cuda_source

    def resolve_python_env(self):
        if self.python_env is not None:
            return self.python_env
        if self._resolved_python_env is not None:
            return self._resolved_python_env
        full_py = PYTHON_ENV_FULL / "bin/python"
        has_full = full_py.is_file() if not self.ssh else (self.read(("test", "-x", str(full_py))).returncode == 0)
        self._resolved_python_env = PYTHON_ENV_FULL if has_full else PYTHON_ENV
        return self._resolved_python_env

    def ensure_scratch_tmp(self, scratch):
        scratch = Path(scratch)
        tmp_dir, var_tmp = scratch / "tmp", scratch / "var-tmp"
        if not self.ssh:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            var_tmp.mkdir(parents=True, exist_ok=True)
        else:
            result = self.read(("mkdir", "-p", str(tmp_dir), str(var_tmp)))
            if result.returncode:
                raise RuntimeError("failed to prepare writable /tmp and /var/tmp in worker scratch")
        return tmp_dir, var_tmp

    def ensure_scratch_pi_settings(self, scratch, public):
        """Ensure /scratch/pi/settings.json is staged even on remote workers with older container entrypoints."""
        if not isinstance(public, dict):
            return
        gen2_pub = public.get("/inputs/gen2")
        if not gen2_pub:
            return
        src = Path(gen2_pub) / "settings.json"
        if not src.is_file():
            return
        scratch = Path(scratch)
        pi_dir = scratch / "pi"
        dst = pi_dir / "settings.json"
        if not self.ssh:
            pi_dir.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
        else:
            result = self.read(("sh", "-c", f"mkdir -p {shlex.quote(str(pi_dir))} && cp {shlex.quote(str(src))} {shlex.quote(str(dst))}"))
            if result.returncode:
                raise RuntimeError("failed to stage /scratch/pi/settings.json in worker scratch")

    def worker_user(self):
        if self._user is not None:
            return self._user
        if not self.ssh:
            uid, gid = os.getuid(), os.getgid()
        else:
            result = self.read(("sh", "-c", 'printf "%s:%s\\n" "$(id -u)" "$(id -g)"'))
            parts = result.stdout.strip().split(":") if result.returncode == 0 else []
            if len(parts) != 2 or not all(part.isdecimal() for part in parts):
                raise RuntimeError("worker user identity is unavailable")
            uid, gid = int(parts[0]), int(parts[1])
        if uid <= 0 or gid <= 0:
            raise RuntimeError("worker user identity must be non-root")
        self._user = (uid, gid)
        return self._user

    def command(self, args):
        return [*self.ssh, shlex.join(args)] if self.ssh else list(args)

    def read(self, args, timeout=15):
        return subprocess.run(self.command(args), capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL, check=False)

    def call(self, *args, timeout=20):
        result = self.read(("docker", *args), timeout)
        if result.returncode:
            detail = _sanitize_docker_output(getattr(result, "stderr", None), max_len=400)
            if not detail:
                detail = _sanitize_docker_output(getattr(result, "stdout", None), max_len=400)
            prefix = "Docker " + args[0] + " failed"
            raise RuntimeError(f"{prefix}: {detail}" if detail else prefix)
        return result.stdout.strip()

    def verify_image(self):
        return self.call("image", "inspect", "--format", "{{.Id}}", self.image)

    def image_rootfs_layers(self):
        raw = self.call("image", "inspect", "--format", "{{json .RootFS.Layers}}", self.image)
        layers = json.loads(raw)
        if not isinstance(layers, list) or not all(isinstance(layer, str) and layer for layer in layers):
            raise RuntimeError("Docker image RootFS layers are unavailable")
        return tuple(layers)

    @staticmethod
    def gpu_device_arg(lease):
        uuids = list(lease.get("gpu_uuids") or ())
        if not uuids and lease.get("gpu_uuid"):
            uuids = [str(lease["gpu_uuid"])]
        if not uuids:
            raise ValueError("GPU lease missing gpu_uuid")
        if len(uuids) == 1:
            return f"device={uuids[0]}"
        # Docker 29.5.3 CSV parser requires quoted device=... when passing multiple comma-separated UUIDs.
        return f'"device={",".join(uuids)}"'

    @staticmethod
    def _standby_root() -> Path:
        raw = (os.environ.get("GEN2_STANDBY_ROOT") or "").strip()
        root = Path(raw) if raw else DEFAULT_STANDBY_ROOT
        reject_gpu16_nfs_on_standby(root, label="standby_root")
        return root

    def _resolve_pi_source(self) -> Path:
        if not is_standby_control_plane():
            return PI
        pi_override = (os.environ.get("GEN2_PI_ROOT") or "").strip()
        runtime_override = (os.environ.get("GEN2_RUNTIME_ROOT") or "").strip()
        if pi_override:
            pi_src = Path(pi_override)
        elif runtime_override:
            pi_src = Path(runtime_override) / "pi-1.8.0"
        else:
            pi_src = self._standby_root() / "runtimes/pi-1.8.0"
        reject_gpu16_nfs_on_standby(pi_src, label="pi_runtime")
        if not self.ssh and not pi_src.is_dir():
            raise PreflightBlocked(f"standby_pi_runtime_unavailable:{pi_src}")
        return pi_src

    def _resolve_catalog_binds(self) -> list[tuple[Path, str, bool]]:
        if not is_standby_control_plane():
            return [
                (CATALOG, "/catalog/ASSET_CATALOG.json", True),
                (CATALOG.with_suffix(".md"), "/catalog/ASSET_CATALOG.md", True),
            ]
        cat_override = (os.environ.get("GEN2_CATALOG_PATH") or "").strip()
        cat_src = Path(cat_override) if cat_override else (self._standby_root() / "asset-catalog/ASSET_CATALOG.json")
        reject_gpu16_nfs_on_standby(cat_src, label="asset_catalog")
        cat_md = cat_src.with_suffix(".md")
        if not self.ssh:
            if not cat_src.is_file():
                raise PreflightBlocked(f"standby_asset_catalog_unavailable:{cat_src}")
            binds = [(cat_src, "/catalog/ASSET_CATALOG.json", True)]
            if cat_md.is_file():
                binds.append((cat_md, "/catalog/ASSET_CATALOG.md", True))
            return binds
        return [
            (cat_src, "/catalog/ASSET_CATALOG.json", True),
            (cat_md, "/catalog/ASSET_CATALOG.md", True),
        ]

    def _stage_shared_host_bin(self, src: Path, name: str, *, work: Path, public: dict | None) -> Path | None:
        """Stage a read-only executable copy of a host CLI/entrypoint on shared disk4 for non-frozen remote runs."""
        if is_standby_control_plane():
            reject_gpu16_nfs_on_standby(work, label="work")
            if isinstance(public, dict) and public.get("/inputs/gen2"):
                reject_gpu16_nfs_on_standby(public["/inputs/gen2"], label="public:/inputs/gen2")
            if is_gpu16_nfs_path(DISK4):
                return None
            shared_root = DISK4.resolve()
        else:
            if is_gpu16_nfs_path(DISK4) and current_host() != "gpu16":
                pub_gen2 = public.get("/inputs/gen2") if isinstance(public, dict) else None
                if not is_gpu16_nfs_path(work) and not (pub_gen2 and is_gpu16_nfs_path(pub_gen2)):
                    return None
            shared_root = DISK4.resolve()
        stage_base: Path | None = None
        if isinstance(public, dict) and public.get("/inputs/gen2"):
            cand = Path(public["/inputs/gen2"]).resolve()
            if cand.is_dir() and cand.is_relative_to(shared_root):
                stage_base = cand / "_host_bins"
        if stage_base is None:
            work_res = Path(work).resolve()
            if work_res.is_relative_to(shared_root):
                stage_base = work_res.parent / "public-config" / "_host_bins"
        if stage_base is None:
            return None
        stage_base.mkdir(mode=0o755, parents=True, exist_ok=True)
        dst = stage_base / name
        tmp = stage_base / f".{name}.{os.getpid()}.tmp"
        tmp.write_bytes(src.read_bytes())
        tmp.chmod(0o555)
        os.replace(tmp, dst)
        return dst

    def create(self, name, command, *, work, scratch, sockets, public, assets, limits, lease=None, model_only=False, extra_env=None):
        if model_only and lease is not None:
            raise ValueError("model_only container must be CPU-only with lease=None")
        standby = is_standby_control_plane()
        if standby:
            reject_gpu16_nfs_on_standby(work, label="work")
            reject_gpu16_nfs_on_standby(scratch, label="scratch")
            reject_gpu16_nfs_on_standby(sockets, label="sockets")
            for target, src in (public or {}).items():
                reject_gpu16_nfs_on_standby(src, label=f"public:{target}")
            for target, src in (assets or {}).items():
                reject_gpu16_nfs_on_standby(src, label=f"assets:{target}")
        tmp_dir, var_tmp = self.ensure_scratch_tmp(scratch)
        self.ensure_scratch_pi_settings(scratch, public)
        binds = [(work, "/work", False), (scratch, "/scratch", False),
                 (tmp_dir, "/tmp", False), (var_tmp, "/var/tmp", False),
                 (sockets, "/run/rsi", True),
                 (self._resolve_pi_source(), str(PI), True)]
        if not model_only:
            binds.extend(self._resolve_catalog_binds())
        cli_src = self.cli_source or Path(__file__).resolve().parent / "cli.py"
        ep_src = Path(__file__).resolve().parents[2] / "docker/gen2-dev/entrypoint"
        host_bins = ((ep_src, "/usr/local/bin/gen2-entrypoint", "gen2-entrypoint"),) if model_only else (
            (cli_src, "/usr/local/bin/rsi", "rsi"),
            (ep_src, "/usr/local/bin/gen2-entrypoint", "gen2-entrypoint"),
        )
        for src, target, bin_name in host_bins:
            if not src.is_file():
                continue
            if not self.ssh:
                if os.access(src, os.X_OK):
                    binds.append((src, target, True))
            elif src.resolve().is_relative_to(DISK4):
                if self.read(("test", "-x", str(src))).returncode == 0:
                    binds.append((src, target, True))
            elif os.access(src, os.X_OK):
                staged = self._stage_shared_host_bin(src, bin_name, work=work, public=public)
                if staged is not None and self.read(("test", "-x", str(staged))).returncode == 0:
                    binds.append((staged, target, True))
        if not model_only and self.image_profile != "vllm":
            binds.append((self.resolve_python_env(), "/python-env", True))
        # Sort target paths by depth so parent mounts (e.g. /inputs/gen2) precede nested mounts (/inputs/gen2/inbox).
        for target, src in sorted({**public, **assets}.items(), key=lambda kv: (kv[0].count("/"), kv[0])):
            binds.append((src, target, True))
        uid, gid = self.worker_user()
        blas_threads = str(min(limits.cpus, 8))
        args = ["create", "--pull=never", "--name", name, "--label", "rsi.gen2.thin=1",
                "--network=none", f"--user={uid}:{gid}", "--cap-drop=ALL",
                "--security-opt=no-new-privileges:true", "--pids-limit", str(limits.pids),
                "--memory", f"{limits.memory_gib}g", "--shm-size", f"{limits.shm_gib}g",
                "--cpus", str(limits.cpus), "--log-driver=json-file", "--log-opt", "max-size=50m",
                "--log-opt", "max-file=3", "--read-only", "--init",
                "-e", "USER=agent", "-e", "LOGNAME=agent",
                "-e", "PI_CODING_AGENT_DIR=/scratch/pi",
                "-e", "PI_OFFLINE=1",
                "-e", f"GEN2_IMAGE_PROFILE={self.image_profile}",
                "-e", f"OMP_NUM_THREADS={limits.cpus}",
                "-e", f"OPENBLAS_NUM_THREADS={blas_threads}",
                "-e", f"MKL_NUM_THREADS={blas_threads}"]
        if model_only:
            args.extend(("-e", "GEN2_MODEL_ONLY=1"))
        elif TASK_RUNTIME_MOUNT in public:
            args.extend(("-e", f"PYTHONPATH={TASK_RUNTIME_SITE}"))
        if extra_env:
            for k, v in extra_env.items():
                if isinstance(k, str) and k and isinstance(v, str):
                    args.extend(("-e", f"{k}={v}"))
        if lease:
            if self.image_profile != "vllm":
                source = self.resolve_cuda_source()
                if self.read(("test", "-x", str(source / "bin/nvcc"))).returncode:
                    raise RuntimeError("CUDA 12.9 devel is unavailable on the worker")
                binds.append((source, str(CUDA), True))
            args.extend(("--runtime=nvidia", "--gpus", self.gpu_device_arg(lease),
                         "-e", "NVIDIA_DRIVER_CAPABILITIES=compute,utility"))
        recursive_ro = self.supports_bind_recursive()
        if standby:
            for source, target, _ in binds:
                reject_gpu16_nfs_on_standby(source, label=f"docker_mount:{target}")
        for source, target, read_only in binds:
            args.extend(("--mount", mount_arg(source, target, read_only, recursive_readonly=recursive_ro)))
        container = self.call(*args, self.image, *command)
        if not FULL_ID.fullmatch(container):
            raise RuntimeError("Docker returned an invalid container ID")
        return container

    def active_jobs(self, container):
        """Detect live tmux sessions or long-running training/worker processes inside the box."""
        if not container:
            return []
        probe = (
            "jobs=''; "
            "if command -v tmux >/dev/null 2>&1; then "
            "  ts=$(tmux list-sessions -F 'tmux:#{session_name}' 2>/dev/null || true); "
            "  [ -n \"$ts\" ] && jobs=\"$jobs$ts\\n\"; "
            "fi; "
            "for p in /proc/[0-9]*/cmdline; do "
            "  [ -r \"$p\" ] || continue; "
            "  cmd=$(tr '\\0' ' ' < \"$p\" 2>/dev/null || true); "
            "  case \"$cmd\" in "
            "    *train*|*torchrun*|*accelerate*|*deepspeed*|*vllm*) jobs=\"$jobs$cmd\\n\" ;; "
            "  esac; "
            "done; "
            "printf '%b' \"$jobs\""
        )
        try:
            res = self.read(("docker", "exec", container, "sh", "-c", probe), timeout=6)
            if res.returncode != 0:
                return []
            return [line.strip()[:160] for line in res.stdout.splitlines() if line.strip()]
        except (OSError, subprocess.SubprocessError):
            return []

    def attach(self, container, log):
        return subprocess.Popen(self.command(("docker", "start", "-a", container)),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)

    def inspect(self, container):
        try:
            result = self.read(("docker", "container", "inspect", "--format", "{{json .State}}", container),
                               timeout=8)
            if result.returncode:
                if result.returncode != 255 and re.search(r"No such (?:container|object):", result.stderr):
                    return "removed"
                return "unknown"
            state = json.loads(result.stdout)
            if state.get("Dead") is True or state.get("Status") in {"created", "exited", "dead"}:
                return "not_running"
            if state.get("Running") is True or state.get("Restarting") is True:
                return "running"
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return "unknown"

    def inspect_oom_killed(self, container) -> bool:
        try:
            result = self.read(("docker", "container", "inspect", "--format", "{{json .State}}", container), timeout=8)
            if result.returncode == 0 and result.stdout.strip():
                return json.loads(result.stdout).get("OOMKilled") is True
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return False

    def stop(self, container):
        try:
            if self.inspect(container) == "running":
                self.read(("docker", "stop", "--time", "5", container), timeout=14)
        except (OSError, subprocess.SubprocessError):
            pass
        return self.inspect(container)

    def remove(self, container):
        state = self.inspect(container)
        if state == "removed":
            return True
        if state != "not_running":
            return False
        try:
            res = self.read(("docker", "rm", container), timeout=20)
        except (OSError, subprocess.SubprocessError):
            return False
        if res.returncode == 255:
            return False
        if res.returncode != 0 and not re.search(r"No such (?:container|object):", res.stderr):
            return False
        return self.inspect(container) == "removed"

    def stage_scratch(self, run_id):
        result = self.read(("mktemp", "-d", f"/mnt/zt/local/gen2-{run_id}.XXXXXXXX"))
        path = Path(result.stdout.strip())
        if result.returncode or path.parent != Path("/mnt/zt/local") or not path.name.startswith(f"gen2-{run_id}."):
            raise RuntimeError("worker scratch is unavailable")
        return path

    def remove_scratch(self, path):
        path = Path(path)
        if path.parent != Path("/mnt/zt/local") or not path.name.startswith("gen2-"):
            raise ValueError("invalid worker scratch path")
        result = self.read(("rm", "-rf", "--", str(path)), timeout=20)
        if result.returncode:
            raise RuntimeError("worker scratch cleanup failed")

    def gpu_inventory(self):
        def query(kind, fields):
            rows = self.read(("nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"), 8)
            if rows.returncode:
                raise RuntimeError("worker GPU telemetry is unavailable")
            return [list(map(str.strip, line.split(","))) for line in rows.stdout.splitlines() if line.strip()]

        apps = query("compute-apps", "gpu_uuid,used_memory")
        external = {}
        for uuid, memory in apps:
            external[uuid] = external.get(uuid, 0) + (int(memory) if memory.isdecimal() else 1 << 30)
        return {int(index): Card(int(index), uuid, model, int(total), int(free), external.get(uuid, 0))
                for index, uuid, model, total, free in query("gpu", "index,uuid,name,memory.total,memory.free")}

    def gpu_busy(self, uuid):
        rows = self.read(("nvidia-smi", "-i", uuid, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"), 5)
        return rows.returncode == 0 and int(rows.stdout) > 0

    def gpu_stats(self, uuid, *, gpu_index=None):
        rows = self.read(
            ("nvidia-smi", "-i", uuid, "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"),
            5,
        )
        if rows.returncode != 0 or not rows.stdout.strip():
            return None
        parts = [p.strip() for p in rows.stdout.splitlines()[0].split(",")]
        if len(parts) != 3 or not all(p.isdecimal() for p in parts):
            return None
        return {
            "gpu_uuid": uuid,
            "gpu_index": gpu_index,
            "util_pct": int(parts[0]),
            "used_mib": int(parts[1]),
            "total_mib": int(parts[2]),
        }

    def lease_gpu_stats(self, lease):
        uuids = list(lease.get("gpu_uuids") or ())
        indices = list(lease.get("gpu_indices") or ())
        if not uuids and lease.get("gpu_uuid"):
            uuids = [str(lease["gpu_uuid"])]
            indices = [lease.get("gpu_index")]
        if not uuids:
            return None
        items = []
        for idx, uuid in enumerate(uuids):
            g_idx = indices[idx] if idx < len(indices) else None
            stat = self.gpu_stats(uuid, gpu_index=g_idx)
            if stat is not None:
                items.append(stat)
        if not items:
            return None
        if len(items) == 1:
            return items[0]
        return {
            "gpu_uuid": items[0]["gpu_uuid"],
            "gpu_index": items[0]["gpu_index"],
            "gpu_count": len(items),
            "util_pct": max(s["util_pct"] for s in items),
            "used_mib": max(s["used_mib"] for s in items),
            "total_mib": max(s["total_mib"] for s in items),
            "gpus": items,
        }
