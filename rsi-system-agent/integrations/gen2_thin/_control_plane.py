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
from .boundary import local_private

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


def gpu16_only() -> None:
    if current_host() != "gpu16":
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


@contextmanager
def reverse_sockets(local_directory: Path, ssh):
    """Keep one GPU16-originated streamlocal tunnel alive for a Docker worker."""
    if not ssh:
        yield local_directory, lambda: True
        return

    base, destination = ssh[:-1], ssh[-1]
    command = [*base, "-o", "SendEnv=-*", destination]
    folder = Path(
        subprocess.check_output(
            [*command, "umask 077 && mktemp -d /tmp/gen2-box.XXXXXXXX"],
            stdin=subprocess.DEVNULL,
            timeout=15,
            text=True,
        ).strip()
    )
    if not re.fullmatch(r"/tmp/gen2-box\.[A-Za-z0-9]{8}", str(folder)):
        raise RuntimeError("invalid box socket directory")
    sockets = sorted(Path(local_directory).glob("*.sock"))
    forwards: list[str] = []
    for path in sockets:
        forwards.extend(("-R", f"{folder / path.name}:{path}"))
    tunnel = None
    try:
        if not sockets:
            yield folder, lambda: True
            return
        tunnel = subprocess.Popen(
            [
                *base,
                "-o", "SendEnv=-*",
                "-o", "ExitOnForwardFailure=yes",
                "-o", "ServerAliveInterval=5",
                "-o", "ServerAliveCountMax=2",
                *forwards,
                "-N",
                destination,
            ],
            stdin=subprocess.DEVNULL,
        )
        until = time.monotonic() + 12
        ready = " && ".join(f"test -S {shlex.quote(str(folder / path.name))}" for path in sockets)
        while tunnel.poll() is None and time.monotonic() < until:
            if subprocess.run([*command, ready], stdin=subprocess.DEVNULL, timeout=6).returncode == 0:
                break
            time.sleep(0.25)
        else:
            raise RuntimeError("box control tunnel failed")
        yield folder, lambda: tunnel.poll() is None
    finally:
        if tunnel and tunnel.poll() is None:
            tunnel.terminate()
            try:
                tunnel.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tunnel.kill()
                tunnel.wait()
        cleanup = shlex.join(["rm", "-rf", "--", str(folder)])
        try:
            subprocess.run(
                [*command, cleanup],
                stdin=subprocess.DEVNULL,
                timeout=8,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            pass


def thin_box_sockets(directory: Path, hostname: str):
    """Open GPU16-to-worker reverse sockets for local or remote registered worker sites."""
    gpu16_only()
    return reverse_sockets(directory, None if hostname == "gpu16" else SITES[hostname].ssh)
