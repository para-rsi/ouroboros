"""Original run state, package restart and cluster continuation paths."""
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from gen2_harness.cluster_probe import COCKPIT, serve_cluster_probes
from gen2_harness.contracts import LaunchConfig
from gen2_harness.gates import Deadline
from gen2_harness.host_handoff import HANDOFF_EXIT, HostHandoff, cockpit_probe, handoff_notice
from gen2_harness.host_tools_server import HostToolsServer
from gen2_harness.ops_wiring import OpsConfig
from gen2_harness.presets import PiPreset
from gen2_harness.run_state import RunState
from scripts import gen2_cluster_supervisor as supervisor
from scripts import gen2_traffic_run as driver
from scripts.gen2_native_precheck import FIXTURE_MODEL, fake_gateway
from test_gen2_host_tools import Judge
from test_gen2_unified_integration import case


def wheel(directory, name):
    filename = f'{name}-1.0-py3-none-any.whl'
    info = f'{name}-1.0.dist-info'
    with ZipFile(directory / filename, 'w') as archive:
        files = {
            f'{name}.py': f'NAME = {name!r}\n',
            f'{info}/WHEEL': 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
            f'{info}/METADATA': f'Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n',
        }
        for path, content in files.items():
            archive.writestr(path, content)
        archive.writestr(f'{info}/RECORD', ''.join(f'{name},,\n' for name in (*files, f'{info}/RECORD')))
    return filename


def test_pi_uses_two_readonly_environment_versions_with_one_session(case):
    launch, work, root = case
    (work / 'candidate').mkdir()
    (work / 'candidate/replay.py').write_text('pass\n')
    wheelhouse, scratch, brief = (root / path for path in ('wheels', 'scratch', 'briefs'))
    for directory in (wheelhouse, scratch, brief):
        directory.mkdir()
    files = tuple(wheel(wheelhouse, name) for name in ('gen2_one', 'gen2_two'))
    host, seed_id = launch(OpsConfig(mode='replay', wheelhouse=wheelhouse, allowed_wheels=files,
                                    online_tools=('install_packages',)),
                           LaunchConfig('gateway', executor='pi', pi_preset=PiPreset(extension_groups=('host-tools',))))
    judge = Judge(host.lock)
    host.run_state = RunState.start(root, host.deadline, started_at=0, budget_seconds=host.budget, driver={})
    tools = HostToolsServer(host, judge, work, brief, 2, host.records[seed_id])
    args = SimpleNamespace(session_mode='stream', executor='pi', dry_run=False, pi_api='openai-responses', model=FIXTURE_MODEL)
    steps = [
        ('install_packages', {'packages': ['gen2-one']}),
        None,
        ('bash', {'command': '/python-env/bin/python -c "import gen2_one; print(gen2_one.NAME)"'}),
        ('install_packages', {'packages': ['gen2-two']}),
        None,
        ('bash', {'command': '/python-env/bin/python -c "import gen2_one, gen2_two; print(gen2_two.NAME)"'}),
    ]
    model = root / 'model.sock'
    with tools.serve() as socket, fake_gateway(model, steps=steps, terminal_text=driver.PI_COMPLETE) as hits:
        driver.research(args, root, scratch, model, socket, tools, None)
    turns = host.ledger.of('tool')
    assert len(turns) == 3 and len({row['session_id'] for row in turns}) == 1
    assert all(row['status'] == 'ok' for row in turns)
    assert 'gen2_one' in json.dumps(hits[3][1])
    assert 'gen2_two' in json.dumps(hits[6][1])
    assert {'gen2-one', 'gen2-two'} == set(RunState.load(root).data['requested_packages'])
    final = host.ops.python_env
    assert final.name == 'venv-v2'
    old = final.with_name('venv-v1')
    assert old.is_dir() and not old.stat().st_mode & 0o222 and not final.stat().st_mode & 0o222
    assert not list(old.glob('lib/python*/site-packages/gen2_two.py'))


def test_resume_run_dir_keeps_clock_session_and_workspace(tmp_path, monkeypatch):
    root = tmp_path / 'shared-run'
    case = tmp_path / 'sealed'
    case.mkdir()
    site = SimpleNamespace(case=case, disk4=tmp_path, aliases=(), hostname='gpu16')
    first = {'session_mode': 'stream', 'executor': 'pi', 'budget_seconds': 28_800, 'replay_window_seconds': 1800,
             'turn_seconds': 900, 'gpu_policy': 'cpu_only', 'gpu_index': None, 'cuda_root': None, 'dry_run': True,
             'preferred_gpu_host': 'gpu16', 'resume_run_dir': None}
    observed = []

    def once(args, site, directory, deadline, *_):
        state = args.run_state
        if observed:
            assert state.data['session_id'] == 'same-pi-session'
            assert state.data['best_candidate_id'] == 'best'
            assert state.data['workspace_base'] == 'workspace-fingerprint'
            assert (directory / 'work/checkpoint').read_text() == 'preserved'
        else:
            state.update(session_id='same-pi-session', best_candidate_id='best', workspace_base='workspace-fingerprint')
            (directory / 'work').mkdir()
            (directory / 'work/checkpoint').write_text('preserved')
        observed.append(deadline)
        return {}

    monkeypatch.setattr(driver, 'run_traffic', once)
    driver.run(SimpleNamespace(**first), site, root)
    driver.run(SimpleNamespace(**(first | {'resume_run_dir': root, 'budget_seconds': 99999})), site, root)
    assert observed[0] == observed[1]
    assert json.loads((root / 'RUN_DEADLINE.json').read_text())['end_at'] == observed[1].run_end


def test_supervisor_restarts_on_gpu16_using_same_shared_run(tmp_path, monkeypatch):
    root = tmp_path / 'run'
    root.mkdir()
    state = RunState.start(root, Deadline(28_800, seal_window=1800), started_at=0, budget_seconds=28_800, driver={})
    state.update(session_id='shared-session', requested_packages=['gen2-one'])
    machine_view = {
        'gpu52': [dict(index=1, model='H100', used_mib=31_000, free_mib=40_000)],
        'gpu16': [dict(index=3, model='H100', used_mib=2048, free_mib=70_000),
                  dict(index=4, model='H100', used_mib=190, free_mib=70_000)],
    }
    monkeypatch.setattr('gen2_harness.gpu_switch.GpuSwitch._reservations', lambda _: ())
    event = HostHandoff(root, 'gpu52', 0, probe=lambda: machine_view, shared_root=tmp_path)
    args = SimpleNamespace(run_dir=root, hostname='gpu52', gpu_index=0, resume=False, driver=Path('driver.py'),
                           upstream='http://127.0.0.1:1', auth_header='bearer')
    launches = []

    def launch(args, driver_args, key):
        launches.append((args.hostname, args.gpu_index, args.resume))
        if args.hostname == 'gpu52':
            assert event.request('same-machine is busy')['target_gpu_index'] == 4
            event.write_request('shared-session', 0)
            return HANDOFF_EXIT
        recovered = RunState.load(root)
        assert recovered.deadline.run_end == 28_800 and recovered.data['requested_packages'] == ['gen2-one']
        arrival = HostHandoff(root, 'gpu16', 4, shared_root=tmp_path).arrival(recovered.data['session_id'], 4)
        assert 'gpu52 GPU 0 to gpu16 GPU 4 (H100, CUDA 12.9)' in handoff_notice(arrival)

        def fake_run(command, **kwargs):
            assert '--resume-run-dir' in command and str(root) in command
            assert command[command.index('--cuda-root') + 1] == '/usr/local/cuda-12.9'
            assert command[command.index('--python-env') + 1] == '/mnt/zt/local/runtimes/ml-py311'
            assert '/usr/local/cuda-13.2' not in command
            assert key.decode() not in command
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(supervisor.subprocess, 'run', fake_run)
        return supervisor.run_worker(args, driver_args, key)

    assert supervisor.supervise(args, ['--model', 'fixture'], b'fixture-secret', launch=launch) == 0
    assert launches == [('gpu52', 0, False), ('gpu16', 4, True)]
    busy = HostHandoff(root, 'gpu52', 0, probe=lambda: {'gpu52': machine_view['gpu52']}, shared_root=tmp_path)
    assert busy.request('No other machines available')['status'] == 'no_free_gpu_in_cluster'
    assert busy.write_request('shared-session', 0) is None


def test_cockpit_simple_machines_supplies_gpu_handoff(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    (run / 'host').mkdir(parents=True)
    a100 = dict(index=4, name='NVIDIA A100', memory_used_mb=12.0, memory_total_mb=81920.0)
    h100 = dict(index=2, name='NVIDIA H100', memory_used_mb=76200.0, memory_total_mb=81559.0)
    legacy = dict(index=3, model='NVIDIA A100', used_mib=25000, free_mib=50000)
    payload = {'machines': [
        dict(machine_id='local', name='GPU16', last_probe=dict(status='online', gpus=[a100])),
        dict(machine_id='gpu52', name='GPU52', last_probe=dict(status='online', gpus=[h100])),
        dict(machine_id='gpu03', name='GPU03', gpus=[legacy]),
        dict(machine_id='gpu81', name='GPU81', last_probe=dict(status='online', gpus=[])),
        dict(machine_id='unconfigured', name='other', gpus=[a100]),
    ]}

    def open_machines(url, *, timeout):
        assert url.endswith('/api/simple/machines') and timeout > 0
        return BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr('gen2_harness.host_handoff.build_opener', lambda _: SimpleNamespace(open=open_machines))
    monkeypatch.setattr('gen2_harness.gpu_switch.GpuSwitch._reservations', lambda _: ())
    inventory = cockpit_probe(COCKPIT)
    assert set(inventory) == {'gpu16', 'gpu52', 'gpu03', 'gpu81'}
    assert inventory['gpu16'] == [dict(index=4, model='NVIDIA A100', used_mib=12, free_mib=81908, reserved=False)]
    assert inventory['gpu52'][0]['free_mib'] == 5359 and inventory['gpu03'] == [legacy]
    handoff = HostHandoff(run, 'gpu52', 0, shared_root=tmp_path)
    decision = handoff.request('GPU contention')
    assert (decision['target_host'], decision['target_gpu_index']) == ('gpu16', 4)


def test_cockpit_failure_uses_shared_supervisor_probe_without_node_ssh(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    (run / 'host').mkdir(parents=True)
    calls = []

    def unavailable(_):
        raise OSError('fixture Cockpit endpoint unavailable')

    def from_supervisor(source):
        calls.append(source)
        return {'gpu81': [dict(index=2, model='H100', used_mib=12, free_mib=79_000)]}

    monkeypatch.setattr('gen2_harness.host_handoff.cockpit_probe', unavailable)
    monkeypatch.setattr('gen2_harness.host_handoff.site_probe', lambda _: pytest.fail('SSH from compute node'))
    monkeypatch.setattr('gen2_harness.gpu_switch.GpuSwitch._reservations', lambda _: ())
    with serve_cluster_probes(run, 'gpu52', from_supervisor):
        handoff = HostHandoff(run, 'gpu52', 0, shared_root=tmp_path, supervised=True)
        decision = handoff.request('GPU contention')
    assert calls == ['gpu52'] and (decision['target_host'], decision['target_gpu_index']) == ('gpu81', 2)


def test_codex_rejects_invalid_tool_inventory_before_creating_run(tmp_path):
    import socket

    model = tmp_path / 'relay.sock'
    inventory = tmp_path / 'tools.json'
    inventory.write_text('{}')
    target = tmp_path / 'unstarted'
    case = tmp_path / 'case'
    case.mkdir()
    site = SimpleNamespace(case=case, disk4=tmp_path, aliases=(), hostname='gpu16')
    args = SimpleNamespace(session_mode='turns', executor='codex', budget_seconds=180, replay_window_seconds=30,
                           turn_seconds=120, gpu_policy='cpu_only', gpu_index=None, cuda_root=None, dry_run=False,
                           preferred_gpu_host='gpu16', model='offline-fixture', gateway_socket=model,
                           codex_tools_json=inventory)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(model))
        with pytest.raises(ValueError, match='tool inventory'):
            driver.run(args, site, target)
    assert not target.exists()
