import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations'))

from gen2_harness.executor import NativeExecutor, PI_TOOLS, RoleSpec
from gen2_harness.sandbox import GATEWAY_URL, Sandbox, SandboxConfig
from scripts.gen2_traffic_precheck import arm_a_plan, check_arm_a, fake_gateway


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


@pytest.mark.parametrize('kind', ['parent', 'direct', 'symlink', 'system'])
def test_mount_whitelist_cannot_include_hidden_scope(roots, kind):
    root, work, private, _ = roots
    alias = root / 'alias'
    alias.symlink_to(private)
    source = {'parent': root, 'direct': private / 'truth', 'symlink': alias, 'system': Path('/run')}[kind]
    with pytest.raises(ValueError, match='protected paths'):
        Sandbox(SandboxConfig(work, root / 'state', {'input': source}, forbidden=(private,)))


def test_namespace_failure_does_not_launch_unsandboxed(roots, monkeypatch):
    root, work, _, approved = roots
    box = Sandbox(SandboxConfig(work, root / 'state', {'input': approved}))
    calls = []

    def disallow(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 1, stdout=b'', stderr=b'permission denied')

    monkeypatch.setattr(subprocess, 'run', disallow)
    with pytest.raises(ValueError, match='isolation probe failed'):
        box.selfcheck()
    assert len(calls) == 1 and calls[0][0] == '/usr/bin/unshare'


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
'''


@pytest.mark.parametrize('engine,fixture,used', [('codex', FAKE_CODEX, 'command_execution'), ('pi', FAKE_PI, 'bash')], ids=['codex', 'pi'])
def test_native_interface_and_transcript(roots, engine, fixture, used):
    root, work, private, approved = roots
    (approved / 'turn.py').write_text(fixture)
    sequence = ('/usr/bin/python3', '-I', '-B', '/input/turn.py')
    adapter = NativeExecutor(engine, root / 'audit')
    started = adapter.isolated_launch(RoleSpec('research', 'start', sequence, 'synthetic', 8),
                                      SandboxConfig(work, root / 'state', {'input': approved}, forbidden=(private,)))
    assert started['status'] == 'ok' and started['tools']['used'] == [used]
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
        assert requests == ['fake_model']


def test_codex_gateway_requires_auditable_effective_tools(roots):
    root, work, _, approved = roots
    with fake_gateway(root / 'relay') as requests:
        adapter = NativeExecutor('codex', root / 'audit')
        with pytest.raises(ValueError, match='actual tool list'):
            adapter.isolated_launch(RoleSpec('director', 'start', ('/usr/bin/false',), 'fixture', 8),
                                    SandboxConfig(work, root / 'state', {'input': approved}, root / 'relay'))
        assert not requests


@pytest.mark.parametrize('extra', [['--offline'], ['--offline=true'], ['--off'], ['--gateway-port=666'],
                                   ['--enable-host-mcp'], ['--enable-host'], ['--auth-m=chatgpt'], ['--', '--offline']])
def test_legacy_arm_rejects_offline_or_conflicting_flags(tmp_path, extra):
    policy = {'model_gateway_endpoints': [{'host': 'model.rsi', 'port': 80}],
              'u': {'public_hosts_cli': ['localhost']}}
    command = arm_a_plan(tmp_path, tmp_path, policy)
    assert check_arm_a(command, policy)['gateway_port'] == 80
    with pytest.raises(ValueError):
        check_arm_a(command + extra, policy)


def test_arm_a_accepts_an_independent_checkout_of_the_pinned_outer_u(tmp_path):
    policy = {'model_gateway_endpoints': [{'host': 'model.rsi', 'port': 80}],
              'u': {'public_hosts_cli': ['localhost']}}
    command = arm_a_plan(tmp_path, tmp_path, policy)
    source = Path(command[1]).parents[1]
    for relative in ('scripts/run_outer_u_v3.py', 'integrations/kaggle-auto/outer_u_v3.py'):
        staged = tmp_path / relative
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes((source / relative).read_bytes())
    command[1] = str(tmp_path / 'scripts/run_outer_u_v3.py')
    assert check_arm_a(command, policy)['auth_mode'] == 'gateway'
    (tmp_path / 'integrations/kaggle-auto/outer_u_v3.py').write_text('# mismatch')
    with pytest.raises(ValueError, match='pinned version'):
        check_arm_a(command, policy)
