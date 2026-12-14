"""GPU16 owns credentials, platform services, and the upstream model relay."""
import os
from pathlib import Path
import shlex
from urllib.parse import urlsplit, urlunsplit

from integrations.gen2_thin._control_plane import Gateway as Gateway, reverse_sockets as reverse_sockets
from integrations.gen2_thin._errors import PreflightBlocked as PreflightBlocked
from integrations.gen2_thin.boundary import local_private
from gen2_harness.presets import current_host


def private_file(path):
    gpu16_only()
    path = local_private(Path(path).resolve(strict=True))
    if not path.is_file() or path.stat().st_mode & 0o077 or path.stat().st_uid != os.getuid():
        raise PreflightBlocked('private_env_file_unavailable')
    return path


def env_file(path, allowed):
    """Read only named variables from a protected GPU16 dotenv file, with no shell evaluation."""
    path = private_file(path)
    result = {}
    for line in path.read_text().splitlines():
        name, sep, value = line.strip().removeprefix('export ').partition('=')
        if sep and (name := name.strip()) in allowed:
            try:
                words = shlex.split(value, comments=True)
            except ValueError:
                raise PreflightBlocked('private_env_file_invalid') from None
            if len(words) != 1 or not words[0].isascii() or not words[0].isprintable():
                raise PreflightBlocked('private_env_file_invalid')
            result[name] = words[0]
    return result


def gpu16_only():
    if current_host() != 'gpu16':
        raise PreflightBlocked('gpu16_control_plane_required')


def thin_box_sockets(directory, hostname):
    """Open the GPU16-to-worker control tunnel for the thin entry point."""
    from gen2_harness.host_handoff import SITES

    gpu16_only()
    return reverse_sockets(directory, None if hostname == 'gpu16' else SITES[hostname].ssh)


def auth_preflight(mode, path=None, *, origin_var='RSI_MODEL_BASE_URL', key_var='KAGGLE_PHANROUTER_API_KEY',
                   header='bearer'):
    gpu16_only()
    if mode != 'gateway' or path is None or header not in ('bearer', 'x-api-key'):
        raise PreflightBlocked('gateway_configuration_unavailable')
    try:
        settings = env_file(path, {key_var, origin_var})
        url = urlsplit(settings[origin_var])
        if (url.scheme not in ('http', 'https') or not url.hostname or url.username is not None
                or url.path.rstrip('/') not in ('', '/v1') or url.query or url.fragment or not settings[key_var]):
            raise ValueError
        url.port
    except (OSError, ValueError, KeyError):
        raise PreflightBlocked('gateway_configuration_unavailable') from None
    return Gateway(urlunsplit((url.scheme, url.netloc, '', '', '')), settings[key_var], header)
