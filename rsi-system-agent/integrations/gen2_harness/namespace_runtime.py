"""Code inside the chroot. Only the judge's mounted UNIX socket can carry model traffic."""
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
                'PI_OFFLINE PI_TELEMETRY CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES'.split())
HOMES = {'HOME': '/state/home', 'CODEX_HOME': '/state/codex',
         'CLAUDE_CONFIG_DIR': '/state/claude', 'PI_CODING_AGENT_DIR': '/state/pi'}


class ModelRelay(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
            upstream.connect('/model.sock')
            peers = {self.request: upstream, upstream: self.request}
            while True:
                for source in select.select(list(peers), [], [])[0]:
                    data = source.recv(65536)
                    if not data:
                        return
                    peers[source].sendall(data)


def run(command):
    os.chdir('/work')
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
    def readonly_mount(name, identity):
        path = '/' + name
        info = os.stat(path)
        return [info.st_dev, info.st_ino] == identity and bool(os.statvfs(path).f_flag & os.ST_RDONLY)

    result = {
        'forbidden_paths_unreadable': all(unreadable(path) for path in spec['denied']),
        'fresh_homes': all(os.environ.get(key) == path and not list(Path(path).iterdir())
                           for key, path in HOMES.items()),
        'clean_environment': set(os.environ) == ENV and os.environ['CUDA_VISIBLE_DEVICES'] == '',
        'private_namespaces': all(os.readlink('/proc/self/ns/' + ns) != host for ns, host in spec['namespaces'].items()),
        'network_closed': network_closed(),
        'readonly_inputs': all(readonly_mount(name, identity) for name, identity in spec['readable'].items()),
        'sentinels_match': all(unreadable(path) if expected is None else Path(path).read_text() == expected
                               for path, expected in spec['sentinels'].items()),
        'gpu_devices_hidden': not list(Path('/dev').glob('nvidia*')) and not Path('/dev/dri').exists(),
    }
    if not child:
        raw = subprocess.check_output([sys.executable, '-I', '-B', __file__, 'child', json.dumps(spec)])
        result['gpu_child'] = json.loads(raw)
    print(json.dumps(result))
    return 0 if all(value is True or isinstance(value, dict) and all(value.values()) for value in result.values()) else 1


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    raise SystemExit(run(args) if action == 'run' else probe(json.loads(args[0]), action == 'child'))
