"""GPU16 credentials, platform services, and upstream model relay."""
import os, shlex
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from ouroboros_harness.presets import current_host
from integrations.ouroboros_core._control_plane import Gateway as Gateway, reverse_sockets as reverse_sockets
from integrations.ouroboros_core._errors import PreflightBlocked as PreflightBlocked
from integrations.ouroboros_core.boundary import local_private
def gpu16_only():
    if current_host() != "gpu16":
        raise PreflightBlocked("gpu16_control_plane_required")
def private_file(path):
    gpu16_only()
    if not (p := local_private(Path(path).resolve(strict=True))).is_file() or p.stat().st_mode & 0o077 or p.stat().st_uid != os.getuid():
        raise PreflightBlocked("private_env_file_unavailable")
    return p
def env_file(path, allowed):
    res = {}
    for line in private_file(path).read_text().splitlines():
        name, sep, val = line.strip().removeprefix("export ").partition("=")
        if sep and (name := name.strip()) in allowed:
            try:
                words = shlex.split(val, comments=True)
            except ValueError:
                raise PreflightBlocked("private_env_file_invalid") from None
            if len(words) != 1 or not words[0].isascii() or not words[0].isprintable():
                raise PreflightBlocked("private_env_file_invalid")
            res[name] = words[0]
    return res
def thin_box_sockets(directory, hostname):
    from ouroboros_harness.host_handoff import SITES
    gpu16_only()
    return reverse_sockets(directory, None if hostname == "gpu16" else SITES[hostname].ssh)
def auth_preflight(mode, path=None, *, origin_var="RSI_MODEL_BASE_URL", key_var="KAGGLE_PHANROUTER_API_KEY", header="bearer"):
    gpu16_only()
    if mode != "gateway" or path is None or header not in ("bearer", "x-api-key"):
        raise PreflightBlocked("gateway_configuration_unavailable")
    try:
        s = env_file(path, {key_var, origin_var})
        u = urlsplit(s[origin_var])
        if u.scheme not in ("http", "https") or not u.hostname or u.username is not None or u.path.rstrip("/") not in ("", "/v1") or u.query or u.fragment or not s[key_var]:
            raise ValueError
        _ = u.port
    except (OSError, ValueError, KeyError):
        raise PreflightBlocked("gateway_configuration_unavailable") from None
    return Gateway(urlunsplit((u.scheme, u.netloc, "", "", "")), s[key_var], header)
