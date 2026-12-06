"""GPU16 owns credentials, platform services, and the upstream model relay."""
from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shlex
import subprocess
from urllib.parse import urlsplit, urlunsplit

from integrations.gen2_thin.boundary import local_private
from gen2_harness.presets import current_host

class PreflightBlocked(ValueError):
    pass


@dataclass(frozen=True)
class Gateway:
    origin: str = field(repr=False)
    key: str = field(repr=False)
    header: str = 'bearer'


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


@contextmanager
def reverse_sockets(local_directory, ssh):
    """Keep one GPU16-originated streamlocal tunnel alive for a Docker worker."""
    import time

    if not ssh:
        yield local_directory, lambda: True
        return

    base, destination = ssh[:-1], ssh[-1]
    command = [*base, '-o', 'SendEnv=-*', destination]
    folder = Path(subprocess.check_output(
        [*command, 'umask 077 && mktemp -d /tmp/gen2-box.XXXXXXXX'],
        stdin=subprocess.DEVNULL, timeout=15, text=True).strip())
    if not re.fullmatch(r'/tmp/gen2-box\.[A-Za-z0-9]{8}', str(folder)):
        raise RuntimeError('invalid box socket directory')
    sockets = sorted(local_directory.glob('*.sock'))
    forwards = []
    for path in sockets:
        forwards.extend(('-R', f'{folder / path.name}:{path}'))
    tunnel = None
    try:
        if not sockets:
            yield folder, lambda: True
            return
        tunnel = subprocess.Popen([*base, '-o', 'SendEnv=-*', '-o', 'ExitOnForwardFailure=yes',
                                   '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=2',
                                   *forwards, '-N', destination], stdin=subprocess.DEVNULL)
        until = time.monotonic() + 12
        ready = ' && '.join(f'test -S {shlex.quote(str(folder / path.name))}' for path in sockets)
        while tunnel.poll() is None and time.monotonic() < until:
            if subprocess.run([*command, ready], stdin=subprocess.DEVNULL, timeout=6).returncode == 0:
                break
            time.sleep(.25)
        else:
            raise RuntimeError('box control tunnel failed')
        yield folder, lambda: tunnel.poll() is None
    finally:
        if tunnel and tunnel.poll() is None:
            tunnel.terminate()
            try:
                tunnel.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tunnel.kill()
                tunnel.wait()
        cleanup = shlex.join(['rm', '-rf', '--', str(folder)])
        try:
            subprocess.run([*command, cleanup], stdin=subprocess.DEVNULL, timeout=8,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            pass
