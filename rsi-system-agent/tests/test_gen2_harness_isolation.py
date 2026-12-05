import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations'))

from gen2_harness.executor import CODEX_COMMAND, PI_COMMAND, NativeExecutor, PI_TOOLS, RoleSpec
from gen2_harness.presets import GpuPolicy
from gen2_harness.sandbox import GATEWAY_URL, MountPolicy, Sandbox, SandboxConfig, inode
from scripts.gen2_native_precheck import (
    FIXTURE_MODEL, HTTP_400_PROMPT, NATIVE_PROMPTS, codex_tools, fake_gateway, resumed_context, stage_runtimes,
)
from scripts.gen2_traffic_precheck import DISK4, DISK4_ALIAS, MULTIPROCESS_PROBE, arm_a_plan, check_arm_a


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


FAKE_CODEX = '''
import json, pathlib, sys
assert '--ignore-user-config' in sys.argv and '--ignore-rules' in sys.argv
assert 'mcp_servers={}' in sys.argv and 'memories' in sys.argv
assert sys.argv[-1] == '-'
work = pathlib.Path('/state/codex/session')
session = 'd0e3957a-ef98-4533-b4a8-cdac88f16ffa'
if 'resume' in sys.argv:
    assert work.read_text() == session and session in sys.argv
else:
    work.write_text(session)
assert sys.stdin.read() in {'start', 'continue'}
print('native stderr full transcript', file=sys.stderr)
print(json.dumps({'type':'thread.started','thread_id':session}))
print(json.dumps({'type':'item.started','item':{'type':'command_execution'}}))
print(json.dumps({'type':'item.completed','item':{'type':'command_execution'}}))
print(json.dumps({'type':'item.completed','item':{'type':'file_change'}}))
print(json.dumps({'type':'turn.completed'}))
'''

FAKE_PI = '''
import json, os, pathlib, sys
assert '--no-extensions' in sys.argv and '--no-mcp' in sys.argv
assert '--no-context-files' in sys.argv
state = pathlib.Path(os.environ['PI_CODING_AGENT_DIR'])
assert json.loads((state/'models.json').read_text())['providers']['gen2']['api'] == 'anthropic-messages'
assert sys.argv[-1] in {'start', 'continue'}
sid = sys.argv[sys.argv.index('--session-id')+1]
session = state/'persisted-session'
if sys.argv[-1] == 'continue':
    assert session.read_text() == sid
else:
    session.write_text(sid)
print(json.dumps({'type':'tool_execution_start','toolName':'bash'}))
print(json.dumps({'type':'agent_end','messages':[{'role':'assistant','stopReason':'stop'}],'willRetry':False}))
print(json.dumps({'type':'agent_settled','aborted':False}))
'''


@pytest.mark.parametrize('engine,fixture,used', [('codex', FAKE_CODEX, ['command_execution', 'file_change']),
                                               ('pi', FAKE_PI, ['bash'])], ids=['codex', 'pi'])
def test_native_interface_and_transcript(roots, engine, fixture, used):
    root, work, private, approved = roots
    (approved / 'turn.py').write_text(fixture)
    sequence = ('/usr/bin/python3', '-I', '-B', '/input/turn.py')
    adapter = NativeExecutor(engine, root / 'audit')
    started = adapter.isolated_launch(RoleSpec('research', 'start', sequence, 'synthetic', 8),
                                      SandboxConfig(work, root / 'state', {'input': approved}, forbidden=(private,)))
    assert started['status'] == 'ok' and started['tools']['used'] == used
    assert started['tools']['mcp'] == [] and started['isolation']['clean_environment']
    with pytest.raises(ValueError, match='own native session'):
        adapter.resume('unowned', 'continue')
    resumed = adapter.resume(started['session_id'], 'continue')
    assert resumed == adapter.collect_receipt() and resumed['session_id'] == started['session_id']
    assert resumed['status'] == 'ok' and Path(resumed['transcript']).read_text()
    assert started['transcript'] != resumed['transcript']
    assert (Path(started['transcript']).parent / 'prompt.txt').read_text() == 'start'
    if engine == 'codex':
        assert 'native stderr full transcript' in Path(started['transcript']).read_text()
    else:
        assert resumed['tools']['effective'] == list(PI_TOOLS)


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


def test_codex_gateway_requires_auditable_effective_tools(roots):
    root, work, _, approved = roots
    with fake_gateway(root / 'relay') as requests:
        adapter = NativeExecutor('codex', root / 'audit')
        with pytest.raises(ValueError, match='actual tool list'):
            adapter.isolated_launch(RoleSpec('director', 'start', ('/usr/bin/false',), 'fixture', 8),
                                    SandboxConfig(work, root / 'state', {'input': approved}, root / 'relay'))
        assert not requests


@pytest.fixture
def arm(tmp_path):
    case = tmp_path / 'case'
    case.mkdir()
    for folder in ('inputs', 't0_baseline', 'grader'):
        (case / folder).mkdir()
    for file in ('T0_START_RECEIPT.json', 'CANDIDATE_CONTRACT.md'):
        (case / file).write_text('fixture')
    policy = {'development_read_only_paths': ['inputs', 't0_baseline', 'T0_START_RECEIPT.json', 'CANDIDATE_CONTRACT.md'],
              'forbidden_read_roots': [str(case / 'grader'), '/tmp/tri-review-', 'old-u-workspace'],
              'model_gateway_endpoints': [{'host': 'model.rsi', 'port': 80}], 'u': {'public_hosts_cli': ['localhost']}}
    return case, policy, arm_a_plan(case, tmp_path, policy)


@pytest.mark.parametrize('extra', [['--offline'], ['--offline=true'], ['--off'], ['--gateway-port=666'],
                                   ['--enable-host-mcp'], ['--enable-host'], ['--auth-m=chatgpt'], ['--', '--offline'],
                                   ['--run-dir=/tmp/old-run'], ['--host-env-file=/tmp/other-env']])
def test_legacy_arm_rejects_offline_or_conflicting_flags(arm, extra):
    case, policy, command = arm
    assert check_arm_a(command, case, policy)['gateway_port'] == 80
    with pytest.raises(ValueError):
        check_arm_a(command + extra, case, policy)


@pytest.mark.parametrize('flag', ['--host-source', '--baseline-dir', '--readonly-path', '--forbidden-root', '--gateway-port'])
@pytest.mark.parametrize('value', [None, '/tmp/replaced'])
def test_arm_a_rejects_missing_or_changed_host_contract(arm, flag, value):
    case, policy, command = arm
    index = command.index(flag)
    command[index:index + 2] = [flag, value] if value is not None else []
    with pytest.raises(ValueError):
        check_arm_a(command, case, policy)


def test_arm_a_accepts_an_independent_checkout_of_the_pinned_outer_u(tmp_path, arm):
    case, policy, command = arm
    source = Path(command[1]).parents[1]
    for relative in ('scripts/run_outer_u_v3.py', 'integrations/kaggle-auto/outer_u_v3.py'):
        staged = tmp_path / relative
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes((source / relative).read_bytes())
    command[1] = str(tmp_path / 'scripts/run_outer_u_v3.py')
    assert check_arm_a(command, case, policy)['auth_mode'] == 'gateway'
    (tmp_path / 'integrations/kaggle-auto/outer_u_v3.py').write_text('# mismatch')
    with pytest.raises(ValueError, match='pinned version'):
        check_arm_a(command, case, policy)


THREAD = {'type': 'thread.started', 'thread_id': 'f3e6d9d2-7c5f-441d-a669-71028141ce29'}
CODEX_OK = {'type': 'turn.completed'}
PI_OK = {'type': 'agent_end', 'messages': [{'role': 'assistant', 'stopReason': 'stop'}], 'willRetry': False}
PI_ERROR = {'type': 'agent_end', 'messages': [{'role': 'assistant', 'stopReason': 'error'}], 'willRetry': False}
SETTLED = {'type': 'agent_settled', 'aborted': False}


@pytest.mark.parametrize('engine,events,tail,expected', [
    ('pi', [PI_ERROR, SETTLED], '', 'invalid'),
    ('pi', [PI_OK], '', 'invalid'),
    ('pi', [PI_OK, {**SETTLED, 'aborted': True}], '', 'invalid'),
    ('pi', [{**PI_ERROR, 'willRetry': True}, SETTLED], '', 'invalid'),
    ('pi', [{**PI_ERROR, 'willRetry': True}, PI_OK, SETTLED], '', 'ok'),
    ('pi', [], '', 'invalid'),
    ('codex', [THREAD, {'type': 'turn.failed'}, CODEX_OK], '', 'invalid'),
    ('codex', [THREAD, CODEX_OK, {'type': 'turn.failed'}], '', 'ok'),
    ('pi', [PI_ERROR, PI_OK, SETTLED], '', 'invalid'),
    ('pi', [PI_OK, SETTLED, PI_ERROR, {**SETTLED, 'aborted': True}], '', 'ok'),
    ('codex', [THREAD], '{"type":"turn.completed"', 'invalid'),
    ('codex', [THREAD], '', 'invalid'),
    ('codex', [], '', 'invalid'),
])
def test_exit_zero_terminal_event_contract(roots, engine, events, tail, expected):
    root, work, _, approved = roots
    (approved / 'turn.py').write_text(
        f'import json, sys\nfor event in {events!r}: print(json.dumps(event))\nsys.stdout.write({tail!r})\n')
    adapter = NativeExecutor(engine, root / 'audit')
    receipt = adapter.isolated_launch(RoleSpec('research', 'start', ('/usr/bin/python3', '/input/turn.py'), 'fixture', 8),
                                      SandboxConfig(work, root / 'state', {'input': approved}))
    assert receipt['exit_code'] == 0 and receipt['status'] == expected


@pytest.mark.parametrize('engine,completed,truncated', [('pi', [PI_OK, SETTLED], [PI_OK]),
                                                       ('codex', [THREAD, CODEX_OK], [THREAD])])
def test_resume_cannot_reuse_previous_turns_completion(roots, engine, completed, truncated):
    root, work, _, approved = roots
    (approved / 'turn.py').write_text(
        f'import json, sys\nfor event in ({truncated!r} if "continue" in sys.argv or "resume" in sys.argv '
        f'else {completed!r}): print(json.dumps(event))\n')
    adapter = NativeExecutor(engine, root / 'audit')
    first = adapter.isolated_launch(RoleSpec('research', 'start', ('/usr/bin/python3', '/input/turn.py'), 'fixture', 8),
                                    SandboxConfig(work, root / 'state', {'input': approved}))
    assert first['status'] == 'ok'
    resumed = adapter.resume(first['session_id'], 'continue')
    assert resumed['exit_code'] == 0 and resumed['status'] == 'invalid'


@pytest.mark.parametrize('skills', [('/work/SKILL.md',), ('/input/one/SKILL.md', '/input/two/SKILL.md')])
def test_pi_skills_cannot_escape_approved_mounts_or_collide(roots, skills):
    root, work, _, approved = roots
    for name in ('one', 'two'):
        (approved / name).mkdir()
        (approved / name / 'SKILL.md').write_text('---\nname: same-skill\ndescription: fixture\n---\n')
    with pytest.raises(ValueError, match='approved read-only mount|distinct atomic'):
        NativeExecutor('pi', root / 'audit').isolated_launch(
            RoleSpec('research', 'start', PI_COMMAND, FIXTURE_MODEL, 8, skills=skills),
            SandboxConfig(work, root / 'state', {'input': approved}))


def test_real_frozen_pi_and_codex_start_and_resume_without_remote_services(roots):
    root, work, private, approved = roots
    mounts = {**stage_runtimes(root), 'input': approved}
    versions = Sandbox(SandboxConfig(work, root / 'versions', mounts, forbidden=(private,)))
    for command, expected in [(('/node/bin/node',), 'v24.21.0'), (PI_COMMAND, '1.8.0'), (CODEX_COMMAND, 'codex-cli ')]:
        done = versions.run([*command, '--version'], timeout=8)
        assert done.returncode == 0 and done.stdout.decode().strip().startswith(expected)
    skill = approved / 'skills' / 'gen2-test-skill'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('---\nname: gen2-test-skill\ndescription: fixture skill\n---\n')
    (approved / 'fixture.mjs').write_text(
        'import { writeFileSync } from "node:fs";\n'
        'export default function(pi) { pi.on("session_start", () => writeFileSync("/work/extension-ok", "yes")); }\n')
    socket = root / 'relay'
    with fake_gateway(socket) as requests:
        for engine, command in [('pi', PI_COMMAND), ('codex', CODEX_COMMAND)]:
            cfg = SandboxConfig(work, root / (engine + '-state'), mounts, socket, (private,))
            adapter = NativeExecutor(engine, root / 'audit',
                                     tool_inventory=(lambda: codex_tools(requests)) if engine == 'codex' else None)
            resources = dict(extensions=('/input/fixture.mjs',), skills=('/input/skills/gen2-test-skill/SKILL.md',)) if engine == 'pi' else {}
            first = adapter.isolated_launch(RoleSpec(engine, NATIVE_PROMPTS[0], command, FIXTURE_MODEL, 25, **resources), cfg)
            assert first['status'] == 'ok' and first['exit_code'] == 0
            resumed = adapter.resume(first['session_id'], NATIVE_PROMPTS[1])
            assert resumed['status'] == 'ok' and resumed['exit_code'] == 0 and resumed['session_id'] == first['session_id']
            assert first['input_tokens'] == resumed['input_tokens'] == 3
            assert resumed_context(requests, engine)
        assert (work / 'extension-ok').read_text() == 'yes'
        assert 'gen2-test-skill' in json.dumps(requests[0][1])
        error = NativeExecutor('pi', root / 'audit').isolated_launch(
            RoleSpec('reject', HTTP_400_PROMPT, PI_COMMAND, FIXTURE_MODEL, 25),
            SandboxConfig(work, root / 'rejected-state', mounts, socket, (private,)))
        assert error['status'] == 'invalid' and error['exit_code'] == 0
        assert 'fixture 400' in Path(error['transcript']).read_text()
        assert [path for path, _ in requests] == ['/v1/messages', '/v1/messages', '/v1/responses', '/v1/responses', '/v1/messages']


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


def test_sandbox_cannot_reopen_native_transcript_pipe(roots):
    root, work, _, approved = roots
    (approved / 'turn.py').write_text(
        '''import errno, json, os, subprocess
code = "import os; os.open('/proc/1/fd/1', os.O_WRONLY)"
child = subprocess.run(['/usr/bin/python3', '-c', code], capture_output=True)
assert child.returncode != 0 and f'[Errno {errno.ENXIO}]'.encode() in child.stderr
''' + f'for event in {[THREAD, CODEX_OK]!r}: print(json.dumps(event))\n')
    adapter = NativeExecutor('codex', root / 'audit')
    receipt = adapter.isolated_launch(RoleSpec('research', 'start', ('/usr/bin/python3', '/input/turn.py'),
                                               'fixture', 8),
                                      SandboxConfig(work, root / 'state', {'input': approved}))
    assert receipt['status'] == 'ok'
    assert len(Path(receipt['transcript']).read_text().splitlines()) == 2
