"""Code inside the chroot. Only the judge's mounted UNIX socket can carry model traffic."""
from contextlib import suppress
import ctypes
import errno
import json
import os
from pathlib import Path
import select
import socket
import socketserver
import subprocess
import sys
import threading

PORT = 18735
ENV = frozenset('PATH LANG TZ TMPDIR HOME CODEX_HOME CLAUDE_CONFIG_DIR PI_CODING_AGENT_DIR '
                'PI_OFFLINE PI_TELEMETRY CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES LD_LIBRARY_PATH'.split())
HOMES = {'HOME': '/state/home', 'CODEX_HOME': '/state/codex',
         'CLAUDE_CONFIG_DIR': '/state/claude', 'PI_CODING_AGENT_DIR': '/state/pi'}


class ModelRelay(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream, suppress(OSError):
            upstream.connect('/model.sock')
            peers = {self.request: upstream, upstream: self.request}
            while peers:
                for source in select.select(list(peers), [], [])[0]:
                    if data := source.recv(65536):
                        peers[source].sendall(data)
                    else:
                        peers.pop(source).shutdown(socket.SHUT_WR)


def lock_cpu_affinity():
    """Keep the Host's taskset cap when its user cgroup has no CPU controller."""
    seccomp = ctypes.CDLL('libseccomp.so.2')
    seccomp.seccomp_init.argtypes = (ctypes.c_uint32,)
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    seccomp.seccomp_rule_add.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint)
    seccomp.seccomp_load.argtypes = (ctypes.c_void_p,)
    seccomp.seccomp_release.argtypes = (ctypes.c_void_p,)
    allow, deny = 0x7fff0000, 0x00050000 | errno.EPERM
    profile = seccomp.seccomp_init(allow)
    if not profile:
        raise RuntimeError('could not initialize sandbox CPU filter')
    try:
        syscall = seccomp.seccomp_syscall_resolve_name(b'sched_setaffinity')
        if syscall < 0 or seccomp.seccomp_rule_add(profile, deny, syscall, 0) or seccomp.seccomp_load(profile):
            raise RuntimeError('could not enforce the sandbox CPU affinity limit')
    finally:
        seccomp.seccomp_release(profile)


def run(command):
    os.chdir('/work')
    if os.environ.pop('GEN2_PIN_CPU') == '1':
        lock_cpu_affinity()
    if not Path('/model.sock').is_socket():
        os.execvpe(command[0], command, os.environ)
    with socketserver.ThreadingTCPServer(('127.0.0.1', PORT), ModelRelay) as relay:
        relay.daemon_threads = True
        threading.Thread(target=relay.serve_forever, daemon=True).start()
        return subprocess.call(command)


def unreadable(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except (FileNotFoundError, PermissionError):
        return True
    os.close(fd)
    return False


def network_closed():
    # A route table with no other interfaces blocks IPv4/IPv6 before any external call.
    links = json.loads(subprocess.check_output(['/usr/bin/ip', '-j', 'link', 'show']))
    if [link['ifname'] for link in links] != ['lo']:
        return False
    with socket.socket() as test:
        test.settimeout(1)
        return test.connect_ex(('192.0.2.1', 443)) in {errno.ENETUNREACH, errno.EHOSTUNREACH}


def probe(spec, child=False):
    def stat_identity(path):
        info = os.stat(path)
        return [info.st_dev, info.st_ino]

    def readonly_mount(name, identity):
        path = '/' + name
        return stat_identity(path) == identity and bool(os.statvfs(path).f_flag & os.ST_RDONLY)

    root, shm = os.statvfs('/'), os.statvfs('/dev/shm')
    result = {
        'forbidden_paths_unreadable': all(unreadable(path) for path in spec['denied']),
        'host_home_unmounted': all(not Path(path).exists() or stat_identity(path) != identity
                                   for path, identity in spec['host_homes'].items()),
        'fresh_homes': all(os.environ.get(key) == path and not list(Path(path).iterdir())
                           for key, path in HOMES.items()),
        'clean_environment': set(os.environ) == ENV and
        os.environ['CUDA_VISIBLE_DEVICES'] == ('0' if spec['devices'] else '') and
        os.environ['NVIDIA_VISIBLE_DEVICES'] == ('0' if spec['devices'] else 'void') and
        bool(os.environ['LD_LIBRARY_PATH']) == spec['cuda_runtime'],
        'private_namespaces': all(os.readlink('/proc/self/ns/' + ns) != host for ns, host in spec['namespaces'].items()),
        'network_closed': network_closed(),
        'readonly_inputs': all(readonly_mount(name, identity) for name, identity in spec['readable'].items()),
        'sentinels_match': all(unreadable(path) if expected is None else Path(path).read_text() == expected
                               for path, expected in spec['sentinels'].items()),
        'gpu_devices_match': sorted(path.name for path in Path('/dev').glob('nvidia*')) ==
        sorted(spec['devices']) and not Path('/dev/dri').exists(),
        'root_tmpfs_limited': root.f_frsize * root.f_blocks == spec['root_bytes'] and root.f_files == spec['root_inodes'],
        'shm_tmpfs_limited': shm.f_frsize * shm.f_blocks == spec['shm_bytes'] and
        Path('/dev/shm').stat().st_mode & 0o7777 == 0o1777,
    }
    if not child:
        done = subprocess.run([sys.executable, '-I', '-B', __file__, 'child', json.dumps(spec)], capture_output=True)
        result['gpu_child'] = json.loads(done.stdout) if done.stdout else False
    print(json.dumps(result))
    return 0 if all(value is True or isinstance(value, dict) and all(value.values()) for value in result.values()) else 1


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    raise SystemExit(run(args) if action == 'run' else probe(json.loads(args[0]), action == 'child'))
