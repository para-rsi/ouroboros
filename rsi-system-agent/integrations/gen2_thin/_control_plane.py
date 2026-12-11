"""Pure-plumbing GPU16 control-plane credential preflight and reverse socket tunneling."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from urllib.parse import urlsplit, urlunsplit

from ._errors import PreflightBlocked
from ._gpu import SITES, current_host
from .boundary import is_gpu16_nfs_path, local_private

DEFAULT_CONTROL_PLANE_HOST = "gpu16"
CONTROL_PLANE_HOST_ENV = "GEN2_CONTROL_PLANE_HOST"
DEFAULT_STANDBY_ROOT = Path("/mnt/zt/local/rsi-standby")
DEFAULT_GATEWAY_ORIGIN_VARS = ("RSI_MODEL_BASE_URL", "OPENAI_BASE_URL")
DEFAULT_GATEWAY_KEY_VARS = ("RSI_MODEL_API_KEY", "PHANROUTER_API_KEY", "OPENAI_API_KEY")


@dataclass(frozen=True)
class Gateway:
    origin: str = field(repr=False)
    key: str = field(repr=False)
    header: str = "bearer"


def private_file(path) -> Path:
    gpu16_only()
    resolved = local_private(Path(path).resolve(strict=True))
    if not resolved.is_file() or resolved.stat().st_mode & 0o077 or resolved.stat().st_uid != os.getuid():
        raise PreflightBlocked("private_env_file_unavailable")
    return resolved


def env_file(path, allowed) -> dict[str, str]:
    """Read only named variables from a protected GPU16 dotenv file, with no shell evaluation."""
    target = private_file(path)
    allowed_set = set(allowed)
    result: dict[str, str] = {}
    for line in target.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and (name := name.strip()) in allowed_set:
            try:
                words = shlex.split(value, comments=True)
            except ValueError:
                raise PreflightBlocked("private_env_file_invalid") from None
            if len(words) != 1 or not words[0].isascii() or not words[0].isprintable():
                raise PreflightBlocked("private_env_file_invalid")
            result[name] = words[0]
    return result


def control_plane_host() -> str:
    """Return the authorized control-plane site name (defaults fail-closed to gpu16)."""
    raw = os.environ.get(CONTROL_PLANE_HOST_ENV, "")
    host = raw.strip().lower()
    if not host:
        return DEFAULT_CONTROL_PLANE_HOST
    if host not in SITES:
        raise PreflightBlocked("gpu16_control_plane_required")
    return host


def is_standby_control_plane() -> bool:
    """Return True when GEN2_CONTROL_PLANE_HOST selects a non-gpu16 standby control plane."""
    return control_plane_host() != DEFAULT_CONTROL_PLANE_HOST


def reject_gpu16_nfs_on_standby(path, *, label: str = "path") -> None:
    """Fail closed lexically on standby before any stat/lstat/resolve/mkdir hits GPU16 NFS."""
    if is_standby_control_plane() and is_gpu16_nfs_path(path):
        raise PreflightBlocked(f"standby_nfs_path_forbidden:{label}:{os.path.normpath(os.fspath(path))}")


def gpu16_only() -> None:
    if current_host() != control_plane_host():
        raise PreflightBlocked("gpu16_control_plane_required")


def auth_preflight(
    mode: str,
    path=None,
    *,
    origin_var: str | tuple[str, ...] = DEFAULT_GATEWAY_ORIGIN_VARS,
    key_var: str | tuple[str, ...] = DEFAULT_GATEWAY_KEY_VARS,
    header: str = "bearer",
) -> Gateway:
    """Validate an explicit gateway env file without hardcoding any business-specific env names."""
    gpu16_only()
    if mode != "gateway" or path is None or header not in ("bearer", "x-api-key"):
        raise PreflightBlocked("gateway_configuration_unavailable")
    origin_vars = (origin_var,) if isinstance(origin_var, str) else tuple(origin_var)
    key_vars = (key_var,) if isinstance(key_var, str) else tuple(key_var)
    try:
        settings = env_file(path, (*origin_vars, *key_vars))
        raw_origin = next((settings[k] for k in origin_vars if settings.get(k)), None)
        raw_key = next((settings[k] for k in key_vars if settings.get(k)), None)
        if not raw_origin or not raw_key:
            raise KeyError("missing_gateway_vars")
        url = urlsplit(raw_origin)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.path.rstrip("/") not in ("", "/v1")
            or url.query
            or url.fragment
        ):
            raise ValueError("invalid_gateway_url")
        _ = url.port
    except (OSError, ValueError, KeyError):
        raise PreflightBlocked("gateway_configuration_unavailable") from None
    return Gateway(urlunsplit((url.scheme, url.netloc, "", "", "")), raw_key, header)


_REMOTE_SOCKET_DIR_RE = re.compile(r"/tmp/gen2-box\.[A-Za-z0-9]{8}")
_MAX_PENDING_CLEANUP = 16


class _ReverseSocketTunnel:
    """Callable streamlocal tunnel handle with safe teardown, bounded cleanup retry, and deadline-clamped rebuild."""

    def __init__(self, local_directory: Path, ssh):
        self.local_directory = Path(local_directory)
        self.ssh = tuple(ssh) if ssh else ()
        if self.ssh:
            self._base = list(self.ssh[:-1])
            self._destination = self.ssh[-1]
            self._command = [*self._base, "-o", "SendEnv=-*", self._destination]
        else:
            self._base = []
            self._destination = ""
            self._command = []
        self.folder: Path = self.local_directory
        self.socket_names: tuple[str, ...] = ()
        self._tunnel = None
        self._open = False
        self._pending_cleanup: list[Path] = []

    @property
    def pending_cleanup(self) -> tuple[Path, ...]:
        return tuple(self._pending_cleanup)

    def __call__(self) -> bool:
        if not self.ssh:
            return True
        if not self._open:
            return False
        if not self.socket_names:
            return True
        return self._tunnel is not None and self._tunnel.poll() is None

    @staticmethod
    def _terminate_tunnel(proc, *, wait_timeout: float = 5.0) -> None:
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=max(0.1, float(wait_timeout)))
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass

    def _record_pending_cleanup(self, folder: Path | None) -> None:
        if not self.ssh or folder is None:
            return
        folder_path = Path(folder)
        if not _REMOTE_SOCKET_DIR_RE.fullmatch(str(folder_path)):
            return
        if folder_path in self._pending_cleanup:
            return
        self._pending_cleanup.append(folder_path)
        if len(self._pending_cleanup) > _MAX_PENDING_CLEANUP:
            del self._pending_cleanup[: len(self._pending_cleanup) - _MAX_PENDING_CLEANUP]

    def _remove_remote_folder(self, folder: Path | None, *, timeout: float = 8.0) -> bool:
        if not self.ssh or folder is None:
            return True
        if not _REMOTE_SOCKET_DIR_RE.fullmatch(str(folder)):
            return True
        cleanup = shlex.join(["rm", "-rf", "--", str(folder)])
        try:
            res = subprocess.run(
                [*self._command, cleanup],
                stdin=subprocess.DEVNULL,
                timeout=max(0.1, float(timeout)),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def _flush_pending_cleanup(self, *, timeout: float = 8.0, max_attempts: int = 4) -> None:
        if not self.ssh or not self._pending_cleanup:
            return
        budget_end = time.monotonic() + max(0.2, float(timeout))
        attempts = 0
        for folder in list(self._pending_cleanup):
            if attempts >= max_attempts:
                break
            remaining = budget_end - time.monotonic()
            if remaining <= 0.05:
                break
            attempts += 1
            if self._remove_remote_folder(folder, timeout=min(4.0, remaining)):
                if folder in self._pending_cleanup:
                    self._pending_cleanup.remove(folder)
            else:
                # Stop flushing on first transport/rm failure; remaining dirs stay queued.
                break

    def _open_fresh(self, *, timeout: float | None = None) -> Path:
        if not self.ssh:
            self.folder = self.local_directory
            self.socket_names = tuple(p.name for p in sorted(self.local_directory.glob("*.sock")))
            self._tunnel = None
            self._open = True
            return self.folder

        deadline = (time.monotonic() + max(0.0, float(timeout))) if timeout is not None else None
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("tunnel rebuild deadline exceeded")

        mktemp_timeout = 15.0 if deadline is None else min(15.0, max(0.1, deadline - time.monotonic()))
        folder = Path(
            subprocess.check_output(
                [*self._command, "umask 077 && mktemp -d /tmp/gen2-box.XXXXXXXX"],
                stdin=subprocess.DEVNULL,
                timeout=mktemp_timeout,
                text=True,
            ).strip()
        )
        if not _REMOTE_SOCKET_DIR_RE.fullmatch(str(folder)):
            raise RuntimeError("invalid box socket directory")
        sockets = sorted(self.local_directory.glob("*.sock"))
        names = tuple(p.name for p in sockets)
        if not sockets:
            if self.socket_names:
                if not self._remove_remote_folder(folder):
                    self._record_pending_cleanup(folder)
                raise RuntimeError("local control sockets disappeared before tunnel rebuild")
            self.folder = folder
            self.socket_names = ()
            self._tunnel = None
            self._open = True
            self._flush_pending_cleanup(timeout=4.0 if deadline is None else max(0.2, min(4.0, deadline - time.monotonic())))
            return folder

        if deadline is not None and time.monotonic() >= deadline:
            if not self._remove_remote_folder(folder, timeout=1.0):
                self._record_pending_cleanup(folder)
            raise TimeoutError("tunnel rebuild deadline exceeded")

        forwards: list[str] = []
        for path in sockets:
            forwards.extend(("-R", f"{folder / path.name}:{path}"))
        tunnel = None
        try:
            tunnel = subprocess.Popen(
                [
                    *self._base,
                    "-o", "SendEnv=-*",
                    "-o", "ExitOnForwardFailure=yes",
                    "-o", "ServerAliveInterval=5",
                    "-o", "ServerAliveCountMax=2",
                    *forwards,
                    "-N",
                    self._destination,
                ],
                stdin=subprocess.DEVNULL,
            )
            until = time.monotonic() + 12.0
            if deadline is not None:
                until = min(until, deadline)
            ready = " && ".join(f"test -S {shlex.quote(str(folder / path.name))}" for path in sockets)
            while tunnel.poll() is None and time.monotonic() < until:
                probe_timeout = min(6.0, max(0.1, until - time.monotonic()))
                if subprocess.run([*self._command, ready], stdin=subprocess.DEVNULL, timeout=probe_timeout).returncode == 0:
                    break
                sleep_for = min(0.25, max(0.0, until - time.monotonic()))
                if sleep_for > 0:
                    time.sleep(sleep_for)
            else:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("tunnel rebuild deadline exceeded")
                raise RuntimeError("box control tunnel failed")
        except BaseException:
            try:
                self._terminate_tunnel(tunnel, wait_timeout=2.0 if deadline is not None else 5.0)
            finally:
                rm_to = 2.0 if deadline is not None else 8.0
                if not self._remove_remote_folder(folder, timeout=rm_to):
                    self._record_pending_cleanup(folder)
            raise

        self.folder = folder
        self.socket_names = names
        self._tunnel = tunnel
        self._open = True
        if self._pending_cleanup:
            if deadline is None:
                self._flush_pending_cleanup(timeout=4.0)
            else:
                rem = deadline - time.monotonic()
                if rem > 1.0:
                    self._flush_pending_cleanup(timeout=min(4.0, rem * 0.25))
        return folder

    def close(self, *, rm_timeout: float = 8.0, wait_timeout: float = 5.0, flush_pending: bool = True) -> None:
        proc = self._tunnel
        folder = self.folder if self.ssh and self._open else None
        self._tunnel = None
        self._open = False
        try:
            self._terminate_tunnel(proc, wait_timeout=wait_timeout)
        finally:
            folder_removed = True
            if folder is not None:
                folder_removed = self._remove_remote_folder(folder, timeout=rm_timeout)
                if not folder_removed:
                    self._record_pending_cleanup(folder)
            if flush_pending and folder_removed and self._pending_cleanup:
                self._flush_pending_cleanup(timeout=rm_timeout)

    def rebuild(self, *, timeout: float | None = None) -> Path:
        if not self.ssh:
            return self._open_fresh(timeout=timeout)
        deadline = (time.monotonic() + max(0.0, float(timeout))) if timeout is not None else None
        if deadline is None:
            self.close(flush_pending=False)
            return self._open_fresh()
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            self.close(rm_timeout=1.0, wait_timeout=0.5, flush_pending=False)
            raise TimeoutError("tunnel rebuild deadline exceeded")
        self.close(
            rm_timeout=min(4.0, max(0.2, rem * 0.25)),
            wait_timeout=min(2.0, max(0.2, rem * 0.2)),
            flush_pending=False,
        )
        rem_after = deadline - time.monotonic()
        if rem_after <= 0.0:
            raise TimeoutError("tunnel rebuild deadline exceeded")
        return self._open_fresh(timeout=rem_after)


@contextmanager
def reverse_sockets(local_directory: Path, ssh):
    """Keep one GPU16-originated streamlocal tunnel alive for a Docker worker."""
    state = _ReverseSocketTunnel(Path(local_directory), ssh)
    folder = state._open_fresh()
    try:
        yield folder, state
    finally:
        state.close()


def thin_box_sockets(directory: Path, hostname: str):
    """Open control-plane-to-worker reverse sockets for local or remote registered worker sites."""
    gpu16_only()
    return reverse_sockets(directory, None if hostname == control_plane_host() else SITES[hostname].ssh)
