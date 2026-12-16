"""Trusted Docker container operations and thin-box bind mounts."""
from contextlib import suppress
from dataclasses import make_dataclass
import json, os, re, shlex, subprocess
from pathlib import Path
from ._control_plane import reject_gpu16_nfs_on_standby
from ._gpu import Card, current_host
from ._host import mask_sensitive_paths, redact_text
from .boundary import CUDA, DISK4, PI, PI_RUNTIME_ENV, PYTHON_ENV, PYTHON_ENV_FULL, SHARED_CUDA, mount_arg

DEFAULT_IMAGE, VLLM_IMAGE = "gen2-dev:full", "gen2-dev:vllm"
IMAGE_PROFILES = {"full": DEFAULT_IMAGE, "vllm": VLLM_IMAGE}
TASK_RUNTIME_MOUNT, TASK_RUNTIME_SITE = "/inputs/task-runtime", "/inputs/task-runtime/site"
FULL_ID = re.compile(r"[0-9a-f]{64}")
_CLEAN_RE, _NOT_FOUND_RE = re.compile(r"(?:\x1b\[[0-9;?]*[ -/]*[@-~]|[\x00-\x1f\x7f]+)"), re.compile(r"No such (?:container|object):", re.IGNORECASE)
_sanitize_docker_output = lambda value, *, max_len=400: redact_text(mask_sensitive_paths(_CLEAN_RE.sub(" ", value.decode("utf-8", "replace") if isinstance(value, (bytes, bytearray)) else str(value or ""))), max_len=max_len)
def _normalize_mounts(items) -> list[tuple[Path, str, bool]]:
    if not items:
        return []
    if isinstance(items, dict):
        return [(Path(v["path"] if isinstance(v, dict) else v), str(k), True) for k, v in sorted(items.items(), key=lambda kv: (str(kv[0]).count("/"), str(kv[0])))]
    out = []
    for e in items:
        if isinstance(e, (str, bytes)) or not isinstance(e, (tuple, list)) or len(e) < 2:
            raise TypeError(f"mount entry must be a (host_path, container_path[, readonly]) tuple, got {e!r}")
        out.append((Path(e[0]), str(e[1]), bool(e[2]) if len(e) > 2 else True))
    return out
_LimitsBase = make_dataclass("_LimitsBase", [("cpus", int, 16), ("memory_gib", int, 64), ("shm_gib", int, 16), ("pids", int, 1024)], frozen=True)
class Limits(_LimitsBase):
    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in vars(self).values()) or self.shm_gib > self.memory_gib:
            raise ValueError("invalid Docker resource limits")
class Docker:
    def __init__(self, image=DEFAULT_IMAGE, *, ssh=(), cuda_source=None, python_env=None, image_profile="full", cli_source=None):
        if image_profile not in IMAGE_PROFILES:
            raise ValueError(f"unsupported image profile: {image_profile}")
        self.image, self.ssh, self.image_profile = image, tuple(ssh), image_profile
        self.cuda_source = Path(cuda_source) if cuda_source is not None else (SHARED_CUDA if SHARED_CUDA.exists() else CUDA)
        self.python_env = Path(python_env) if python_env is not None else (PYTHON_ENV_FULL if (PYTHON_ENV_FULL / "bin/python").is_file() else PYTHON_ENV)
        self.cli_source, self._supports_bind_recursive, self._user = (Path(cli_source) if cli_source else None), None, None
    def supports_bind_recursive(self) -> bool:
        if self._supports_bind_recursive is None:
            m = None if not self.ssh else re.match(r"(\d+)", (res.stdout if hasattr(res := self.read(["docker", "version", "--format", "{{.Server.Version}}"], timeout=8), "stdout") else str(res)).strip())
            self._supports_bind_recursive = (not self.ssh) or bool(m and int(m[1]) >= 25)
        return self._supports_bind_recursive
    command = lambda self, cmd: [*self.ssh, " ".join(shlex.quote(str(c)) for c in cmd)] if self.ssh else list(cmd)
    read = lambda self, cmd, timeout=15.0: subprocess.run(self.command(cmd), capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL, check=False)
    def call(self, cmd, *extra, check: bool = True, timeout: float = 120.0):
        as_str = isinstance(cmd, str)
        res = self.read(("docker", cmd, *extra) if as_str else list(cmd), timeout=timeout)
        if check and res.returncode != 0:
            raise RuntimeError(f"docker failed ({res.returncode}): {_sanitize_docker_output(res.stderr or res.stdout)}")
        return res.stdout.strip() if as_str else res
    def verify_image(self, *, manifest=None) -> str:
        return self.call("image", "inspect", "--format", "{{.Id}}", self.image, timeout=30.0)
    def image_rootfs_layers(self) -> tuple[str, ...]:
        layers = json.loads(self.call("image", "inspect", "--format", "{{json .RootFS.Layers}}", self.image, timeout=30.0))
        if not isinstance(layers, list) or not all(isinstance(x, str) and x for x in layers):
            raise RuntimeError("Docker image RootFS layers unavailable")
        return tuple(layers)
    def worker_user(self) -> tuple[int, int]:
        if self._user is None:
            if not self.ssh:
                self._user = (os.getuid(), os.getgid())
            else:
                res = self.read(("sh", "-c", 'printf "%s:%s\\n" "$(id -u)" "$(id -g)"'))
                pts = res.stdout.strip().split(":") if res.returncode == 0 else []
                if len(pts) != 2 or not all(p.isdecimal() for p in pts):
                    raise RuntimeError("worker user identity unavailable")
                self._user = (int(pts[0]), int(pts[1]))
        return self._user
    @staticmethod
    def gpu_device_arg(lease_or_gpu) -> str:
        if isinstance(lease_or_gpu, dict):
            uuids = [str(u) for u in (lease_or_gpu.get("gpu_uuids") or ()) if u] or ([str(u)] if (u := lease_or_gpu.get("gpu_uuid") or lease_or_gpu.get("uuid")) else [])
            if not uuids:
                raise ValueError("GPU lease missing gpu_uuid")
            return f"device={uuids[0]}" if len(uuids) == 1 else f'"device={",".join(uuids)}"'
        val = str(lease_or_gpu).strip()
        return val if val.startswith(("device=", '"device=')) else (f'"device={val}"' if "," in val else f"device={val}")
    def inspect(self, container_id: str) -> str:
        with suppress(OSError, ValueError, subprocess.SubprocessError):
            res = self.read(["docker", "container", "inspect", "--format", "{{json .State}}", container_id], timeout=8.0)
            if res.returncode != 0:
                return "removed" if res.returncode != 255 and _NOT_FOUND_RE.search(res.stderr or "") else "unknown"
            st = json.loads(res.stdout)
            return "not_running" if (st.get("Dead") is True or st.get("Status") in {"created", "exited", "dead"}) else ("running" if (st.get("Running") is True or st.get("Restarting") is True) else "unknown")
        return "unknown"
    def inspect_oom_killed(self, container_id: str) -> bool:
        with suppress(OSError, ValueError, subprocess.SubprocessError):
            res = self.read(["docker", "container", "inspect", "--format", "{{json .State}}", container_id], timeout=8.0)
            return res.returncode == 0 and bool(res.stdout.strip()) and json.loads(res.stdout).get("OOMKilled") is True
        return False
    def stage_scratch(self, run_id: str) -> Path:
        base = Path(f"/tmp/gen2-scratch/{run_id}")
        self.call(["mkdir", "-p", str(base)], check=False, timeout=30.0)
        return base
    remove_scratch = lambda self, scratch: self.call(["rm", "-rf", str(scratch)], check=False, timeout=30.0) and None
    def gpu_inventory(self) -> dict[int, Card]:
        res, cards = self.call(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"], check=False, timeout=30.0), {}
        for ln in (res.stdout if hasattr(res, "stdout") else str(res)).splitlines():
            if len(p := [x.strip() for x in ln.split(",")]) >= 6:
                with suppress(ValueError):
                    cards[int(p[0])] = Card(int(p[0]), p[1], p[2], int(p[3]), int(p[4]), int(p[5]))
        return cards
    def gpu_stats(self, uuid: str, *, gpu_index=None) -> dict | None:
        res = self.read(("nvidia-smi", "-i", str(uuid), "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"), timeout=5.0)
        pts = [p.strip() for p in res.stdout.splitlines()[0].split(",")] if (res.returncode == 0 and res.stdout.strip()) else []
        return {"gpu_uuid": uuid, "gpu_index": gpu_index, "util_pct": int(pts[0]), "used_mib": int(pts[1]), "total_mib": int(pts[2])} if len(pts) == 3 and all(p.isdecimal() for p in pts) else None
    def lease_gpu_stats(self, lease: dict | None) -> dict | None:
        if not isinstance(lease, dict):
            return None
        uuids = list(lease.get("gpu_uuids") or ([lease["gpu_uuid"]] if lease.get("gpu_uuid") else ([lease["uuid"]] if lease.get("uuid") else [])))
        idxs = list(lease.get("gpu_indices") or lease.get("indices") or [lease.get("gpu_index", lease.get("index"))])
        items = [s for i, u in enumerate(uuids) if (s := self.gpu_stats(u, gpu_index=idxs[i] if i < len(idxs) else None)) is not None]
        return None if not items else (items[0] if len(items) == 1 else {"gpu_uuid": items[0]["gpu_uuid"], "gpu_index": items[0]["gpu_index"], "gpu_count": len(items), "util_pct": max(s["util_pct"] for s in items), "used_mib": max(s["used_mib"] for s in items), "total_mib": max(s["total_mib"] for s in items), "gpus": items})
    def create(self, run_id: str, command=None, *, work=None, mounts=(), public=None, assets=None, sockets=None, scratch: Path | None = None, gpu=None, lease=None, env: dict | None = None, extra_env: dict | None = None, limits: Limits | None = None, model_only: bool = False, workdir: str = "/work") -> str:
        lim, rr, gpu_spec, (uid, gid) = limits or Limits(), self.supports_bind_recursive(), (lease if lease else gpu), self.worker_user()
        blas = str(min(lim.cpus, 8))
        cmd = [*(["docker", "create", "--pull=never", "--name", run_id, "--entrypoint", "/usr/local/bin/gen2-entrypoint", "--log-opt", "max-size=50m", "--log-opt", "max-file=3"] if command is not None else ["docker", "run", "-d"]), "--read-only", "--init", "--network=none", f"--user={uid}:{gid}", "--cpus", str(lim.cpus), "--memory", f"{lim.memory_gib}g", "--shm-size", f"{lim.shm_gib}g", "--pids-limit", str(lim.pids), "--cap-drop=ALL", "--security-opt=no-new-privileges:true", "-w", workdir, "--label", "rsi.gen2.thin=1", "--label", f"gen2.run_id={run_id}", "--label", f"gen2.host={current_host()}", *(["--gpus", self.gpu_device_arg(gpu_spec)] if gpu_spec else [])]
        cli_src, ep_src = self.cli_source or Path(__file__).resolve().parent / "cli.py", Path(__file__).resolve().parents[2] / "docker/gen2-dev/entrypoint"
        if not ep_src.is_file():
            ep_src = Path(__file__).with_name("gen2-entrypoint")
        binds = [(Path(work), workdir, False)] if work else []
        if scratch:
            binds.extend((Path(scratch), dst, False) for dst in ("/scratch", "/tmp", "/var/tmp"))
        if sockets:
            binds.extend([(Path(p), f"/run/rsi/{n}", True) for n, p in sockets.items()] if isinstance(sockets, dict) else [(Path(sockets), "/run/rsi", True)])
        for items in (mounts, public, assets):
            binds.extend(_normalize_mounts(items))
        pi_dir = Path(v).expanduser() if (v := os.environ.get(PI_RUNTIME_ENV, "").strip()) else PI
        node = pi_dir.parent / "node-v24.21.0"
        if not node.exists():
            node = DISK4 / "runtimes/node-v24.21.0"
        bins = [(ep_src, "/usr/local/bin/gen2-entrypoint"), (pi_dir, str(pi_dir)), (node, str(node))]
        if not model_only:
            bins.extend([(cli_src, "/usr/local/bin/rsi"), (None if self.image_profile == "vllm" else self.python_env, "/python-env"), (self.cuda_source if gpu_spec and self.image_profile != "vllm" else None, str(CUDA))])
        binds.extend((Path(src), dst, True) for src, dst in bins if src and Path(src).exists() and not (self.ssh and Path(src) in (cli_src, ep_src) and not str(src).startswith("/mnt/zt/disk4/")))
        seen = set()
        for src, dst, ro in binds:
            if dst not in seen:
                seen.add(dst)
                reject_gpu16_nfs_on_standby(src, label="mount")
                cmd.extend(["--mount", mount_arg(src, dst, ro, recursive_readonly=rr)])
        merged = {"RSI_MODEL_SHIM": "1", "RSI_EGRESS_SHIM": "1", "HOME": "/scratch/home", "TMPDIR": "/scratch/tmp", "XDG_CACHE_HOME": "/scratch/.cache", "USER": "agent", "LOGNAME": "agent", "PI_CODING_AGENT_DIR": "/scratch/pi", "PI_OFFLINE": "1", "RSI_PI_RUNTIME_DIR": str(pi_dir), "GEN2_PI_CLI_BIN": str(pi_dir / "bin/pi"), "GEN2_PI_DIST_DIR": str(pi_dir / "node_modules/@earendil-works/pi-coding-agent/dist"), "GEN2_IMAGE_PROFILE": self.image_profile, "OMP_NUM_THREADS": str(lim.cpus), "OPENBLAS_NUM_THREADS": blas, "MKL_NUM_THREADS": blas, **({"GEN2_MODEL_ONLY": "1"} if model_only else {}), **({"PYTHONPATH": TASK_RUNTIME_SITE} if TASK_RUNTIME_MOUNT in seen else {}), **(env or {}), **(extra_env or {})}
        for k, v in merged.items():
            cmd.extend(["-e", f"{k}={v}"])
        res = self.call([*cmd, self.image, *([*command] if command is not None else ["sleep", "infinity"])], timeout=120.0)
        out = (res.stdout if hasattr(res, "stdout") else str(res)).strip().splitlines()[-1].strip()
        if not FULL_ID.fullmatch(out):
            raise RuntimeError(f"unexpected container id: {out!r}")
        return out
    attach = lambda self, cid, log: subprocess.Popen(self.command(["docker", "start", "-a", cid]), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    exec = lambda self, cid, cmd, *, timeout=300.0, check=True: self.call(["docker", "exec", cid, *cmd], check=check, timeout=timeout)
    exec_async = lambda self, cid, cmd, *, stdout=None, stderr=None: subprocess.Popen(self.command(["docker", "exec", cid, *cmd]), stdout=stdout, stderr=stderr)
    def active_jobs(self, container_id: str | None) -> list[str]:
        res = self.call(["docker", "exec", container_id, "ps", "-eo", "pid,comm"], check=False, timeout=15.0) if container_id else None
        return [ln.strip() for ln in (res.stdout or "").splitlines()[1:] if ln.strip() and "sleep" not in ln and "ps" not in ln] if res else []
    def stop(self, container_id: str, *, timeout: int = 5) -> str:
        if not container_id:
            return "removed"
        with suppress(OSError, subprocess.SubprocessError):
            if self.inspect(container_id) == "running":
                self.read(["docker", "stop", "-t", str(timeout), container_id], timeout=timeout + 15)
        return self.inspect(container_id)
    def remove(self, container_id: str) -> bool:
        if not container_id:
            return True
        try:
            res = self.read(["docker", "rm", "-f", container_id], timeout=60.0)
        except (OSError, subprocess.SubprocessError):
            return False
        return False if (res.returncode == 255 or (res.returncode != 0 and not _NOT_FOUND_RE.search(res.stderr or ""))) else self.inspect(container_id) == "removed"
