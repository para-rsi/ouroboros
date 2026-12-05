"""Create and freeze a Host-owned Python environment for a single task."""

from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
import grp
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import pwd
import re
import shutil
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit

from ._host import identifier, locked, read_object, write_object
from ._offline_python import relay_stream

DEFAULT_CACHE = Path("/mnt/zt/local/pip-cache")
_DEFAULT_PACKAGE_PROXY = "http://127.0.0.1:17891"
REQUIREMENT = re.compile(r"([A-Za-z0-9](?:[A-Za-z0-9_.-]*[A-Za-z0-9])?)(?:==([0-9][A-Za-z0-9.+!_-]*))?")


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirements(requirements: Iterable[str]) -> dict[str, str | None]:
    if isinstance(requirements, str):
        raise ValueError("Expected a list of package names or exact version pins")
    result = {}
    for spec in requirements:
        match = REQUIREMENT.fullmatch(spec) if isinstance(spec, str) else None
        if match is None:
            raise ValueError("Expected a package name or an exact version pin")
        name = _normalize(match[1])
        if name in result:
            raise ValueError("Duplicate dependency in package list")
        result[name] = match[2]
    return dict(sorted(result.items()))


def _run(argv: list[str], env: dict[str, str], deadline: float, step: str) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"Python environment timed out during {step}")
    try:
        done = subprocess.run(argv, env=env, cwd=env["HOME"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=remaining, check=True)
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"Python environment timed out during {step}") from None
    except (subprocess.CalledProcessError, OSError):
        raise RuntimeError(f"Python environment failed during {step}") from None
    return done.stdout


def _run_isolated(
    argv: list[str], env: dict[str, str], deadline: float, step: str, *,
    venv: Path, wheelhouse: Path | None, readonly: bool, cache: Path | None = None, proxy=None,
) -> str:
    with tempfile.TemporaryDirectory(prefix=".install-root-", dir=venv.parent) as root:
        command = [
            "/usr/bin/unshare", "--user", "--map-root-user", "--mount", "--net",
            "--pid", "--fork", "--kill-child", "--propagation", "private",
            str(Path(sys._base_executable).resolve()), "-I", "-S",
            str(Path(__file__).with_name("_offline_python.py")),
            root, str(venv), str(wheelhouse) if wheelhouse is not None and wheelhouse.is_dir() else "",
            "ro" if readonly else "rw", str(cache or ""), str(proxy or ""), *argv,
        ]
        return _run(command, env, deadline, step)


@contextmanager
def _package_proxy(proxy_url, index_url, timeout):
    proxy, index = urlsplit(proxy_url or ''), urlsplit(index_url)
    if (proxy.scheme != 'http' or not proxy.hostname or not proxy.port or proxy.username is not None
            or proxy.path or proxy.query or proxy.fragment):
        raise PermissionError('Live downloads require a Host-configured HTTP package proxy')
    allowed = {f'{index.hostname}:{index.port or 443}'.encode()}
    if index.hostname == 'pypi.org':
        allowed.add(b'files.pythonhosted.org:443')

    class Connect(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(timeout)
            with self.request.makefile('rb', buffering=0) as stream:
                line = stream.readline(1024)
            fields = line.rstrip(b'\r\n').split(b' ')
            if len(fields) != 3 or fields[0] != b'CONNECT' or fields[1].lower() not in allowed:
                self.request.sendall(b'HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n')
                return
            with socket.create_connection((proxy.hostname, proxy.port), timeout=timeout) as upstream:
                upstream.sendall(line)
                relay_stream(self.request, upstream)

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

        def handle_error(self, request, address):
            # pip receives a connection failure without exposing index or network details in the Host log.
            pass

    with tempfile.TemporaryDirectory(prefix='gen2-pip-') as root:
        path = Path(root) / 'proxy'
        with Server(str(path), Connect) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .1}, daemon=True)
            thread.start()
            try:
                yield path
            finally:
                server.shutdown()
                thread.join()


def _set_venv_readonly(venv: Path) -> None:
    for path in (*venv.rglob("*"), venv):
        if not path.is_symlink():
            path.chmod(path.stat().st_mode & ~0o222)


def _remove_venv(venv: Path) -> None:
    # A failure writing the receipt can leave a frozen tree to clean up.
    for directory, _, _ in os.walk(venv):
        path = Path(directory)
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
    shutil.rmtree(venv)


class IsolatedEnv:
    def __init__(
        self, root: Path, *, mode: str, wheelhouse: Path | None = None,
        allowed_wheels: Iterable[str] = (), cache_dir: Path = DEFAULT_CACHE,
        allowed_sdists: Iterable[str] = (), index_url: str | None = None,
        proxy_url: str | None = _DEFAULT_PACKAGE_PROXY, timeout: float = 120,
    ):
        if mode not in ("blind", "replay", "live"):
            raise ValueError("Expected blind, replay, or live mode")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Expected a finite positive install timeout")
        self.root = Path(root).resolve()
        self.mode = mode
        self.wheelhouse = Path(wheelhouse).resolve() if wheelhouse is not None else None
        self.allowed_wheels = tuple(sorted(set(allowed_wheels)))
        sources = _requirements(allowed_sdists)
        if any(version is not None for version in sources.values()):
            raise ValueError('The Host source allowlist expects package names')
        self.allowed_sdists = frozenset(sources)
        self.cache_dir = Path(cache_dir).resolve()
        self.index_url = index_url
        self.proxy_url = proxy_url
        self.timeout = timeout

    def _local_wheels(self, requirements: dict[str, str | None]) -> list[str]:
        wheels = []
        for file in self.allowed_wheels:
            if not re.fullmatch(r"[A-Za-z0-9_.+-]+\.whl", file):
                raise ValueError("Invalid wheel basename in Host allowlist")
            name, _, tail = file[:-4].partition("-")
            version, _, tags = tail.partition("-")
            if not version or not tags:
                raise ValueError("Malformed wheel name in Host allowlist")
            wheels.append((_normalize(name), version, file))

        chosen = []
        for name, pin in requirements.items():
            matches = [file for dist, version, file in wheels
                       if dist == name and (pin is None or version == pin)]
            if len(matches) != 1 or self.wheelhouse is None:
                raise PermissionError("Each offline dependency needs one matching Host-allowed wheel")
            chosen.append(str(self.wheelhouse / matches[0]))
        return chosen

    def _live_index(self) -> str:
        index = urlsplit(self.index_url or "")
        if (index.scheme != "https" or not index.hostname or index.username is not None
                or index.query or index.fragment):
            raise PermissionError("Live installs require an approved HTTPS package index")
        return self.index_url

    def freeze(self, task_id: str, requirements: Iterable[str] = (), *, network: bool = False) -> dict:
        """Return the frozen inventory and interpreter path for an authorized task."""
        if type(network) is not bool:
            raise ValueError("Expected a boolean network setting")
        if network and self.mode != "live":
            raise PermissionError("This task mode allows only offline wheels")
        task_id = identifier(task_id)
        requested = _requirements(requirements)
        if network:
            index = self._live_index()
            packages = [f"{name}=={version}" if version else name
                        for name, version in requested.items()]
        else:
            packages = self._local_wheels(requested)

        home = self.root / task_id
        venv_root = home / "venv"
        python = venv_root / "bin" / "python"
        receipt_path = home / "ENV_RECEIPT.json"
        install = {"mode": self.mode, "network": network, "requirements": requested,
                   "wheels": [] if network else [Path(p).name for p in packages]}
        sources = sorted(requested.keys() & self.allowed_sdists) if network else []
        if sources:
            install['allowed_sdists'] = sources
        env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "PIP_CONFIG_FILE": os.devnull,
               "PIP_NO_INPUT": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
        pip = [str(python), "-I", "-B", "-m", "pip", "--disable-pip-version-check", "--no-input"]
        interpreter = {"implementation": sys.implementation.name, "version": platform.python_version(),
                       "machine": platform.machine()}
        with locked(self.root / f"{task_id}.lock"):
            deadline = time.monotonic() + self.timeout

            def run(argv: list[str], step: str, *, readonly: bool = False, download=False) -> str:
                proxy = _package_proxy(self.proxy_url, index, self.timeout) if download else nullcontext()
                with proxy as relay:
                    return _run_isolated(argv, env, deadline, step, venv=venv_root, readonly=readonly,
                                         wheelhouse=None if network else self.wheelhouse,
                                         cache=self.cache_dir if download else None, proxy=relay)

            def inventory(*, readonly: bool) -> dict:
                rows = json.loads(run(pip + ["list", "--format=json"], "inventory", readonly=readonly))
                return dict(sorted((_normalize(row["name"]), row["version"]) for row in rows))

            if home.is_symlink() or venv_root.is_symlink() or receipt_path.is_symlink():
                raise ValueError("Task environment paths must be Host-owned")
            if self.wheelhouse is not None and (
                self.wheelhouse.is_relative_to(venv_root) or venv_root.is_relative_to(self.wheelhouse)
            ):
                raise ValueError("The task venv and wheelhouse need separate directories")
            if receipt_path.is_file():
                receipt = read_object(receipt_path, "environment receipt")
                if receipt.get("install") != install or receipt.get("interpreter") != interpreter:
                    raise PermissionError("Task environment is already frozen for different inputs")
                if receipt != self._receipt(task_id, install, interpreter, inventory(readonly=True), python):
                    raise ValueError("Frozen task environment inventory changed")
                _set_venv_readonly(venv_root)
                return receipt

            if not network and any(
                not Path(p).is_file() or not Path(p).resolve().is_relative_to(self.wheelhouse) for p in packages
            ):
                raise PermissionError("Host-allowed wheel is unavailable in the local wheelhouse")
            home.mkdir(mode=0o700, exist_ok=True)
            if venv_root.exists():
                _remove_venv(venv_root)
            try:
                venv_root.mkdir(mode=0o700)
                executable = str(Path(sys._base_executable).resolve())
                run([executable, "-I", "-m", "venv", str(venv_root)], "venv creation")
                if packages:
                    install_args = ["install", "--only-binary=:all:", "--no-deps"]
                    if network:
                        if self.cache_dir.is_relative_to(home) or home.is_relative_to(self.cache_dir):
                            raise ValueError('The live cache and task environment need separate directories')
                        self.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                        install_args += ["--index-url", index, "--cache-dir", str(self.cache_dir),
                                         "--retries", "0", "--timeout", str(max(1, math.ceil(self.timeout)))]
                        if sources:
                            install_args += ['--no-binary=' + ','.join(sources), '--no-build-isolation']
                    else:
                        install_args += ["--no-index", "--no-cache-dir"]
                    run(pip + install_args + packages, "package install", download=network)
                run(pip + ["check"], "dependency check", readonly=True)
                receipt = self._receipt(task_id, install, interpreter, inventory(readonly=True), python)
                _set_venv_readonly(venv_root)
                write_object(receipt_path, receipt)
                return receipt
            except BaseException:
                if venv_root.is_dir() and not receipt_path.is_file():
                    _remove_venv(venv_root)
                raise

    @staticmethod
    def _receipt(task_id: str, install: dict, interpreter: dict, packages: dict, python: Path) -> dict:
        manifest = {"schema_version": 1, "interpreter": interpreter, "install": install, "packages": packages}
        encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        return {**manifest, "task_id": task_id, "python": str(python),
                "environment_sha256": hashlib.sha256(encoded).hexdigest()}


def docker_group_diagnostic(socket_path: Path = Path("/var/run/docker.sock")) -> dict:
    """Inspect the current account, session groups and socket filesystem access."""
    uid = os.getuid()
    user = pwd.getpwuid(uid)
    try:
        gid = grp.getgrnam("docker").gr_gid
    except KeyError:
        gid = None
    try:
        sock = stat.S_ISSOCK(socket_path.stat().st_mode)
    except FileNotFoundError:
        sock = False
    return {
        "account": user.pw_name,
        "docker_group_exists": gid is not None,
        "configured_member": gid in os.getgrouplist(user.pw_name, user.pw_gid),
        "session_member": gid in [os.getgid(), *os.getgroups()],
        "socket_exists": sock,
        "socket_read_write": sock and os.access(socket_path, os.R_OK | os.W_OK),
    }
