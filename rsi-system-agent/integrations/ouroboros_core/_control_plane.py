"""Control-plane host guard, gateway env-file loading, and reverse SSH socket tunnel."""
from contextlib import contextmanager, suppress
from dataclasses import make_dataclass
import os, subprocess
from pathlib import Path
from ._errors import PreflightBlocked
from ._gpu import SITES, current_host
from ._subscription_auth import TOKEN_STORE, TokenStore
from .boundary import is_gpu16_nfs_path

CONTROL_PLANE_ENV, CONTROL_PLANE_HOSTS = "GEN2_CONTROL_PLANE_HOST", frozenset({"gpu16", "gpu52"})
Gateway = make_dataclass("Gateway", [("origin", str), ("key", str), ("header", str, "bearer"), ("source", str | None, None)], frozen=True)
def control_plane_host() -> str:
    if (cp := (os.environ.get(CONTROL_PLANE_ENV) or "gpu16").strip().lower()) not in CONTROL_PLANE_HOSTS:
        raise PreflightBlocked(f"gpu16_control_plane_required: unsupported control plane host {cp!r}")
    return cp
is_control_plane_standby = lambda: control_plane_host() != "gpu16"
def gpu16_only() -> str:
    if (h := current_host()) != (cp := control_plane_host()):
        raise PreflightBlocked(f"gpu16_control_plane_required: control plane restricted to {cp}, current host is {h}")
    return h
def reject_gpu16_nfs_on_standby(path: Path | str, *, label: str = "path") -> None:
    if is_control_plane_standby() and is_gpu16_nfs_path(path):
        raise PreflightBlocked(f"{label} cannot use GPU16 NFS on standby control plane: {path}")
def env_file(path: Path | str, *, allowed: set[str] | None = None) -> dict[str, str]:
    if (p := Path(path).expanduser()).is_symlink() or not p.is_file():
        raise PreflightBlocked(f"missing or symlink env file: {p}")
    out = {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        if (s := ln.strip()) and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            if allowed is None or k in allowed:
                out[k] = v.strip().strip('"').strip("'")
    return out
def auth_preflight(mode: str, path=None, *, origin_var=("RSI_MODEL_ORIGIN", "OPENAI_BASE_URL"), key_var=("RSI_MODEL_API_KEY", "OPENAI_API_KEY"), header: str = "bearer", store=None):
    if mode == "subscription":
        return (store or TokenStore(path or TOKEN_STORE)).validate()
    if mode != "gateway" or not path:
        raise PreflightBlocked(f"unsupported auth mode: {mode!r}" if mode != "gateway" else "gateway mode requires env file path")
    ov, kv = ((origin_var,) if isinstance(origin_var, str) else tuple(origin_var)), ((key_var,) if isinstance(key_var, str) else tuple(key_var))
    vals = env_file(path, allowed=set(ov) | set(kv))
    origin, key = next((vals[k] for k in ov if vals.get(k)), ""), next((vals[k] for k in kv if vals.get(k)), "")
    if not origin or not key:
        raise PreflightBlocked(f"gateway env {path} missing origin or key")
    return Gateway(origin=origin.rstrip("/"), key=key, header=header, source=str(path))
class _ReverseSocketTunnel:
    def __init__(self, local_directory: Path, ssh):
        self.local_directory, self.ssh, self.proc = Path(local_directory), tuple(ssh or ()), None
        self.remote_directory = Path(f"/tmp/gen2-sock-{self.local_directory.name}")
    def start(self) -> "_ReverseSocketTunnel":
        if not self.ssh:
            return self
        socks = [p.name for p in sorted(self.local_directory.glob("*.sock"))] or ["host.sock", "model.sock"]
        subprocess.run([*self.ssh, f"mkdir -p {self.remote_directory} && rm -f {self.remote_directory}/*.sock"], check=False, timeout=15)
        cmd = [*self.ssh[:1], "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", *self.ssh[1:], *[a for n in socks for a in ("-R", f"{self.remote_directory / n}:{self.local_directory / n}")]]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return self
    __call__ = lambda self: True if not self.ssh else (self.proc is not None and self.proc.poll() is None)
    def rebuild(self) -> None:
        self.close(), self.start()
    def close(self) -> None:
        if self.proc is not None:
            with suppress(OSError):
                self.proc.terminate(), self.proc.wait(timeout=5)
            self.proc = None
@contextmanager
def reverse_sockets(local_directory: Path, ssh):
    tun = _ReverseSocketTunnel(local_directory, ssh).start()
    try:
        yield (tun.remote_directory if ssh else Path(local_directory)), tun
    finally:
        tun.close()
def thin_box_sockets(directory: Path, hostname: str):
    return gpu16_only() and reverse_sockets(directory, None if hostname == control_plane_host() else SITES[hostname].ssh)
