"""Trusted Docker operations and the run's only writable bind mounts."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from gen2_harness.gpu_switch import Card

from .boundary import CATALOG, CUDA, PI, PYTHON_ENV, SHARED_CUDA, mount_arg

DEFAULT_IMAGE = "gen2-dev:batch2-jammy"
FULL_ID = re.compile(r"[0-9a-f]{64}")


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
    def __init__(self, image, *, ssh=(), cuda_source=None):
        self.image, self.ssh = image, tuple(ssh)
        self.cuda_source = cuda_source
        self._user = None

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
            raise RuntimeError("Docker " + args[0] + " failed")
        return result.stdout.strip()

    def verify_image(self):
        return self.call("image", "inspect", "--format", "{{.Id}}", self.image)

    def create(self, name, command, *, work, scratch, sockets, public, assets, limits, lease=None):
        binds = [(work, "/work", False), (scratch, "/scratch", False), (sockets, "/run/rsi", True),
                 (PYTHON_ENV, "/python-env", True), (PI, str(PI), True),
                 (CATALOG, "/catalog/ASSET_CATALOG.json", True),
                 (CATALOG.with_suffix(".md"), "/catalog/ASSET_CATALOG.md", True)]
        binds.extend((src, target, True) for target, src in {**public, **assets}.items())
        uid, gid = self.worker_user()
        args = ["create", "--pull=never", "--name", name, "--label", "rsi.gen2.thin=1",
                "--network=none", f"--user={uid}:{gid}", "--cap-drop=ALL",
                "--security-opt=no-new-privileges:true", "--pids-limit", str(limits.pids),
                "--memory", f"{limits.memory_gib}g", "--shm-size", f"{limits.shm_gib}g",
                "--cpus", str(limits.cpus), "--log-driver=json-file", "--log-opt", "max-size=50m",
                "--log-opt", "max-file=3", "--read-only", "--init",
                "-e", "USER=agent", "-e", "LOGNAME=agent",
                "-e", f"OMP_NUM_THREADS={limits.cpus}", "-e", "OPENBLAS_NUM_THREADS=1",
                "-e", "MKL_NUM_THREADS=1"]
        if lease:
            source = self.cuda_source
            if source is None:
                source = CUDA if self.read(("test", "-x", str(CUDA / "bin/nvcc"))).returncode == 0 else SHARED_CUDA
            if self.read(("test", "-x", str(source / "bin/nvcc"))).returncode:
                raise RuntimeError("CUDA 12.9 devel is unavailable on the worker")
            binds.append((source, str(CUDA), True))
            args.extend(("--runtime=nvidia", "--gpus", f"device={lease['gpu_uuid']}",
                         "-e", "NVIDIA_DRIVER_CAPABILITIES=compute,utility"))
        for source, target, read_only in binds:
            args.extend(("--mount", mount_arg(source, target, read_only)))
        container = self.call(*args, self.image, *command)
        if not FULL_ID.fullmatch(container):
            raise RuntimeError("Docker returned an invalid container ID")
        return container

    def attach(self, container, log):
        return subprocess.Popen(self.command(("docker", "start", "-a", container)),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)

    def inspect(self, container):
        try:
            result = self.read(("docker", "container", "inspect", "--format", "{{json .State}}", container),
                               timeout=8)
            if result.returncode:
                if re.search(r"No such (?:container|object):", result.stderr):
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

    def stop(self, container):
        try:
            if self.inspect(container) == "running":
                self.read(("docker", "stop", "--time", "5", container), timeout=14)
        except (OSError, subprocess.SubprocessError):
            pass
        return self.inspect(container)

    def remove(self, container):
        if self.inspect(container) == "not_running":
            self.call("rm", container)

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
