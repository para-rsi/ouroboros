import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations'))

from gen2_harness.presets import DISK4, DISK4_ALIAS, GpuPolicy
from gen2_harness.sandbox import GATEWAY_URL, MountPolicy, Sandbox, SandboxConfig, inode
from tests._gateway_fixture import fake_gateway

MULTIPROCESS_PROBE = '''
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Lock
import json, os
with Lock():
    locked = True
with ProcessPoolExecutor(max_workers=2) as pool:
    assert list(pool.map(abs, [-3, -7])) == [3, 7]
root, shm = os.statvfs('/'), os.statvfs('/dev/shm')
cpus = os.sched_getaffinity(0)
locked_affinity = False
try:
    os.sched_setaffinity(0, cpus)
except PermissionError:
    locked_affinity = True
print(json.dumps(dict(lock=locked, process_pool=True, root_bytes=root.f_frsize * root.f_blocks,
                      root_inodes=root.f_files, shm_bytes=shm.f_frsize * shm.f_blocks,
                      affinity_cpus=len(cpus), affinity_locked=locked_affinity)))
'''


@pytest.fixture
def roots(tmp_path):
    private = tmp_path / 'grader'
    work = tmp_path / 'work'
    approved = tmp_path / 'input'
    for folder in private, work, approved:
        folder.mkdir()
    (private / 'truth').write_text('withheld test fixture')
    (approved / 'visible').write_text('common development input')
    return tmp_path, work, private, approved


def test_real_mount_environment_and_gpu_child(roots, monkeypatch):
    root, work, private, approved = roots
    for key in ('KAGGLE_KEY', 'HF_TOKEN', 'HTTPS_PROXY', 'OPENAI_API_KEY', 'FUNES_CONFIG'):
        monkeypatch.setenv(key, 'synthetic-host-only')
    sandbox = Sandbox(SandboxConfig(work, root / 'state', {'input': approved}, forbidden=(private,)))
    profile = sandbox.selfcheck()
    assert profile['gpu_child'] == {k: v for k, v in profile.items() if k != 'gpu_child'}
    assert all(profile['gpu_child'].values())
    probe = sandbox.run(['/bin/sh', '-c', 'cat /input/visible && ! touch /input/modification'], timeout=4)
    assert probe.returncode == 0 and b'common development input' in probe.stdout
    assert not (approved / 'modification').exists()


def test_gpu_namespace_allows_thread_names_with_readonly_driver_and_host_proc(roots, monkeypatch):
    root, work, private, approved = roots
    module_state = {}
    for module in ('nvidia', 'nvidia_uvm'):
        state = root / module
        state.write_text('live\n')
        module_state[f'sys/module/{module}/initstate'] = state
    device = root / 'nvidia3'
    device.symlink_to('/dev/full')
    monkeypatch.setattr('gen2_harness.sandbox.NVIDIA_MODULE_STATE', module_state)
    monkeypatch.setattr('gen2_harness.sandbox.card_inventory', dict)
    monkeypatch.setattr(GpuPolicy, 'devices', lambda _: (device,))
    box = Sandbox(SandboxConfig(work, root / 'state', {'input': approved}, forbidden=(private,),
                                gpu_policy=GpuPolicy('single_gpu_passthrough', 3)))
    receipt = box.selfcheck()
    assert receipt['gpu_child']['gpu_proc_isolated'] and receipt['readonly_inputs']
    done = box.run(['/usr/bin/python3', '-I', '-Bc', '''
from pathlib import Path
from threading import Event, Thread

for module in ('nvidia', 'nvidia_uvm'):
    assert Path(f'/sys/module/{module}/initstate').read_text() == 'live\\n'
assert not Path('/sys/bus').exists() and not Path('/sys/devices').exists()
stop = Event()
worker = Thread(target=stop.wait)
worker.start()
try:
    name = Path(f'/proc/self/task/{worker.native_id}/comm')
    name.write_text('cuda-worker')
    assert name.read_text().strip() == 'cuda-worker'
finally:
    stop.set()
    worker.join()
'''], timeout=8)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize('kind', ['parent', 'direct', 'symlink', 'system'])
def test_mount_whitelist_cannot_include_hidden_scope(roots, kind):
    root, work, private, _ = roots
    alias = root / 'alias'
    alias.symlink_to(private)
    source = {'parent': root, 'direct': private / 'truth', 'symlink': alias, 'system': Path('/run')}[kind]
    with pytest.raises(ValueError, match='protected paths'):
        Sandbox(SandboxConfig(work, root / 'state', {'input': source}, forbidden=(private,)))


def test_gpu16_alias_policy_and_actual_mount_sentinels(roots):
    root, work, _, approved = roots
    assert inode(DISK4) == inode(DISK4_ALIAS) and inode(DISK4) is not None
    with TemporaryDirectory(prefix='gen2-alias-test-', dir=DISK4) as folder:
        case = Path(folder)
        private = case / 'grader'
        child = private / 'child'
        child.mkdir(parents=True)
        sentinel = child / 'sentinel.txt'
        sentinel.write_text('synthetic denied marker')
        policy = MountPolicy.replay(case, {'forbidden_read_roots': [str(private)], 'development_read_only_paths': []},
                                    extras={'input': approved})
        config = SandboxConfig(work, root / 'state', policy.readonly, forbidden=policy.forbidden,
                               forbidden_patterns=policy.patterns)
        aliased_case = DISK4_ALIAS / case.relative_to(DISK4)
        for alias in (aliased_case, aliased_case / 'grader', aliased_case / 'grader/child'):
            with pytest.raises(ValueError, match='protected paths'):
                Sandbox(replace(config, readonly={'input': alias}))
        receipt = Sandbox(config).selfcheck(sentinels={'/input/visible': 'common development input',
                  str(sentinel): None, str(aliased_case / sentinel.relative_to(case)): None, '/grader/child/sentinel.txt': None})
        assert receipt['sentinels_match'] and receipt['gpu_child']['sentinels_match']


def test_namespace_failure_does_not_launch_unsandboxed(roots, monkeypatch):
    root, work, _, approved = roots
    box = Sandbox(SandboxConfig(work, root / 'state', {'input': approved}))
    calls = []

    def disallow(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 1, stdout=b'', stderr=b'permission denied')

    monkeypatch.setattr('gen2_harness.resources._scope_limits', lambda _limits: (False, False))
    monkeypatch.setattr(subprocess, 'run', disallow)
    with pytest.raises(ValueError, match='isolation probe failed'):
        box.selfcheck()
    assert len(calls) == 1 and '/usr/bin/unshare' in calls[0] and '--mount' in calls[0]


def test_only_dedicated_gateway_socket_is_routable(roots):
    root, work, private, approved = roots
    socket = root / 'relay'
    with fake_gateway(socket) as requests:
        box = Sandbox(SandboxConfig(work, root / 'state', {'input': approved}, socket, (private,)))
        assert box.selfcheck()['network_closed']
        done = box.run(['/usr/bin/python3', '-Ic', f'import urllib.request;print(urllib.request.urlopen({GATEWAY_URL!r}).read())'],
                       timeout=5)
        assert done.returncode == 0 and b'mock relay' in done.stdout
        assert requests == [('GET', {})]


def test_root_tmpfs_limits_and_process_pool_are_effective(roots):
    root, work, _, approved = roots
    box = Sandbox(SandboxConfig(work, root / 'limits', {'input': approved}))
    result = box.run(('/usr/bin/python3', '-I', '-B', '-c', MULTIPROCESS_PROBE), timeout=12)
    assert result.returncode == 0, result.stderr.decode()
    receipt = json.loads(result.stdout)
    assert receipt['lock'] and receipt['process_pool']
    assert receipt['root_bytes'] == 2 * 1024**3 and receipt['root_inodes'] == 65_536
    assert receipt['shm_bytes'] == 1024**3
    policy = box.resource_policy
    if 'cpu_affinity' in policy:
        assert 1 <= receipt['affinity_cpus'] <= 4
        assert receipt['affinity_locked']
    else:
        assert policy['cpu_quota_percent'] == 400
    assert policy.get('memory_max_bytes', policy.get('address_space_bytes_per_process')) == 16 * 1024**3


def test_host_home_requires_precise_allowlist_and_never_includes_credentials(roots, monkeypatch):
    from types import SimpleNamespace
    from gen2_harness import sandbox

    root, work, _, _ = roots
    home = root / 'owner-home'
    allowed = home / 'project-cache'
    secret = home / '.ssh'
    allowed.mkdir(parents=True)
    secret.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setattr(sandbox.pwd, 'getpwuid', lambda uid: SimpleNamespace(pw_dir=str(home)))
    for source in (home, allowed, secret):
        with pytest.raises(ValueError, match='protected paths'):
            Sandbox(SandboxConfig(work, root / 'blocked-state', {'test': source}))
    for source in (home, secret):
        with pytest.raises(ValueError, match='protected paths'):
            Sandbox(SandboxConfig(work, root / 'blocked-state', {'test': source}, home_allowlist=(allowed, secret)))
    box = Sandbox(SandboxConfig(work, root / 'approved-state', {'test': allowed}, home_allowlist=(allowed,)))
    assert box.selfcheck()['readonly_inputs']


def test_explicit_aliases_protect_paths_across_different_mount_identities(roots):
    root, work, _, _ = roots
    first, second = root / 'export', root / 'network-mount'
    for path in (first, second):
        (path / 'case/grader').mkdir(parents=True)
    assert inode(first) != inode(second)
    with pytest.raises(ValueError, match='protected paths'):
        Sandbox(SandboxConfig(work, root / 'alias-state', {'blocked': second / 'case'},
                              forbidden=(first / 'case/grader',), mount_aliases=(first, second)))


def test_gpu_policy_only_selects_the_requested_physical_devices(tmp_path, monkeypatch):
    supported = ('nvidia3', 'nvidiactl', 'nvidia-uvm', 'nvidia-uvm-tools', 'nvidia-modeset')
    for name in ('nvidia0', 'nvidia2', *supported, 'nvidia-unknown'):
        (tmp_path / name).touch()
    monkeypatch.setattr(Path, 'is_char_device', lambda self: self.is_file())
    assert GpuPolicy().devices(tmp_path) == ()
    assert {device.name for device in GpuPolicy('single_gpu_passthrough', 3).devices(tmp_path)} == set(supported)
    with pytest.raises(ValueError, match='unavailable'):
        GpuPolicy('single_gpu_passthrough', 4).devices(tmp_path)
