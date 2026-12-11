#!/usr/bin/env python3
"""Start Gen2 on one of four machines and follow its shared handoff request."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from threading import Thread

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'integrations'), str(REPO)]

from integrations.gen2_ops._host import read_object, write_object
from gen2_harness.cluster_probe import serve_cluster_probes
from gen2_harness.host_handoff import HANDOFF_EXIT, SITES, TARGET_BUSY_EXIT, site_probe
from gen2_harness.model_relay import ModelRelay
from gen2_harness.presets import DISK4, current_host
from gen2_harness.run_state import RunState

LOCAL_FLAGS = {'--hostname', '--preferred-gpu-host', '--run-dir', '--resume-run-dir', '--gpu-index', '--gpu-policy',
               '--python-env', '--cuda-root', '--gateway-socket', '--relay-audit-log', '--codex-tools-json', '--cluster-supervised'}


def thin_box_sockets(directory, hostname):
    """Open the GPU16-to-worker control tunnel for the thin entry point."""
    from integrations.gen2_ops.control_plane import gpu16_only, reverse_sockets

    gpu16_only()
    return reverse_sockets(directory, None if hostname == 'gpu16' else SITES[hostname].ssh)


def run_worker(args, driver_args, key):
    site = SITES[args.hostname]
    run_dir = args.run_dir
    with tempfile.TemporaryDirectory(prefix='gen2-model-relay-') as folder:
        socket = Path(folder) / 'relay.sock'
        audit = run_dir.with_name(run_dir.name + '.relay.jsonl')
        inventory = Path(folder) / 'tools.json' if '--executor' in driver_args and (
            driver_args[driver_args.index('--executor') + 1] == 'codex') else None
        with ModelRelay(socket, args.upstream, args.auth_header, key.decode('ascii'), audit,
                        tool_inventory=inventory) as relay:
            thread = Thread(target=relay.serve_forever, daemon=True)
            thread.start()
            launch = ['--hostname', site.hostname, '--preferred-gpu-host', site.hostname, '--cluster-handoff', '--cluster-supervised',
                      '--gpu-policy', 'single_gpu_passthrough', '--gpu-index', str(args.gpu_index),
                      '--python-env', str(site.python_env), '--cuda-root', str(site.cuda_root),
                      '--gateway-socket', str(socket), '--relay-audit-log', str(audit),
                      '--resume-run-dir' if args.resume else '--run-dir', str(run_dir)]
            if inventory:
                launch.extend(('--codex-tools-json', str(inventory)))
            try:
                return subprocess.run([sys.executable, '-B', str(args.driver), *launch, *driver_args],
                                      stdin=subprocess.DEVNULL).returncode
            finally:
                relay.shutdown()
                thread.join()


def remote_worker(args, driver_args, key):
    site = SITES[args.hostname]
    worker = [str(site.python_env / 'bin/python'), '-B', str(Path(__file__).resolve()), '--worker',
              '--hostname', args.hostname, '--gpu-index', str(args.gpu_index), '--run-dir', str(args.run_dir),
              '--driver', str(args.driver), '--upstream', args.upstream, '--auth-header', args.auth_header]
    if args.resume:
        worker.append('--resume')
    worker.extend(('--', *driver_args))
    if current_host() == args.hostname:
        if not (site.python_env / 'bin/python').is_file() or not site.cuda_root.is_dir():
            return TARGET_BUSY_EXIT
        command = worker
    else:
        ready = f'test -x {shlex.quote(worker[0])} && test -d {shlex.quote(str(site.cuda_root))}'
        command = [*site.ssh, f'{ready} || exit {TARGET_BUSY_EXIT}; exec {shlex.join(worker)}']
    with serve_cluster_probes(args.run_dir, args.hostname, lambda source: dict(site_probe(source))):
        return subprocess.run(command, input=key + b'\n').returncode


def supervise(args, driver_args, key, *, launch=remote_worker):
    path = args.run_dir / 'host/HANDOFF_REQUEST.json'

    def pending():
        request = read_object(path, 'handoff request')
        state = RunState.load(args.run_dir)
        if request['run_dir'] != str(args.run_dir) or request['session_id'] != state.data['session_id']:
            raise ValueError('Handoff request does not match the persisted run and session')
        return request, state

    def select(request):
        args.hostname, args.gpu_index = request['target_host'], request['target_gpu_index']
        if args.hostname not in SITES or type(args.gpu_index) is not int or args.gpu_index < 0:
            raise ValueError('Unsupported handoff target')
        args.resume = True

    if args.resume and path.is_file():
        request, _ = pending()
        select(request)
    while True:
        exit_code = launch(args, driver_args, key)
        if exit_code not in (HANDOFF_EXIT, TARGET_BUSY_EXIT) or not path.is_file():
            return exit_code
        request, state = pending()
        if exit_code == TARGET_BUSY_EXIT:
            if request['alternatives']:
                target, *remaining = request['alternatives']
                request.update(target, alternatives=remaining)
                write_object(path, request)
            else:
                path.unlink()
                state.update(handoff_notice='No replacement GPU remained idle with a local runtime. Continue on the original machine.')
                args.hostname, args.gpu_index = request['source_host'], request['source_gpu_index']
                continue
        select(request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--hostname', choices=tuple(SITES), required=True)
    parser.add_argument('--gpu-index', type=int, required=True)
    parser.add_argument('--driver', type=Path, default=REPO / 'scripts/gen2_traffic_run.py')
    parser.add_argument('--upstream', required=True)
    parser.add_argument('--auth-header', choices=('bearer', 'x-api-key'), default='bearer')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('driver_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    driver_args = args.driver_args
    if driver_args[:1] == ['--']:
        driver_args = driver_args[1:]
    args.run_dir, args.driver = args.run_dir.resolve(), args.driver.resolve(strict=True)
    if (not args.run_dir.is_relative_to(DISK4.resolve()) or args.gpu_index < 0
            or any(item.split('=')[0] in LOCAL_FLAGS for item in driver_args) or '--dry-run' in driver_args):
        parser.error('Cluster runs need a shared disk4 directory and supervisor-owned machine arguments')
    if args.worker and current_host() != args.hostname:
        parser.error('Worker reached the wrong host')
    key = sys.stdin.buffer.readline().rstrip(b'\r\n')
    if not key or not key.isascii() or not key.decode('ascii').isprintable():
        parser.error('Provide the model relay key on stdin')
    try:
        return (run_worker if args.worker else supervise)(args, driver_args, key)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Cluster launch failed: {error if isinstance(error, ValueError) else type(error).__name__}\n')


if __name__ == '__main__':
    sys.exit(main())
