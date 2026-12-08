#!/usr/bin/env python3
"""Run one Gen2 TrafficFlowBench research agent against the sealed replay contract."""
import argparse
from contextlib import closing, nullcontext
from dataclasses import replace
import json
from pathlib import Path
import os
import stat
import subprocess
import sys
import tempfile
import time
from uuid import uuid4


REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'integrations'), str(REPO)]

from integrations.gen2_ops._host import locked, read_object

from gen2_harness.briefs import turn_telemetry, write_briefs
from gen2_harness.budget import native_limit
from gen2_harness.contracts import LaunchConfig, artifact_hash, copy_artifact, local_path
from gen2_harness.executor import CODEX_COMMAND, PI_APIS, PI_COMMAND, PI_COMPLETE, NativeExecutor, RoleSpec
from gen2_harness.gates import Deadline, require
from gen2_harness.gpu_switch import GpuSwitch, TargetBusy
from gen2_harness.cluster_probe import COCKPIT
from gen2_harness.host_handoff import HANDOFF_EXIT, TARGET_BUSY_EXIT, HostHandoff, handoff_notice
from gen2_harness.host_loop import Host
from gen2_harness.host_tools_server import HostToolsServer, MAX_REQUEST, judge_timeout
from gen2_harness.ledger import write_json
from gen2_harness.model_relay import disabled_tool
from gen2_harness.ops_wiring import OpsConfig
from gen2_harness.presets import COMPETITION_SKILLS, EXTENSION_GROUPS, GpuPolicy, PiPreset, add_site_arguments, site_from_args
from gen2_harness.resources import ResourceLimits, run_scratch
from gen2_harness.run_state import RunState
from scripts.gen2_native_precheck import FIXTURE_MODEL, codex_tools, fake_gateway, stage_codex, traffic_fixture
from scripts.gen2_traffic_judge import RUNS_SUBDIR, SYSTEM_PYTHON, TrafficJudge, case_inputs, shared_residuals, traffic_scratch

DATA_CONTRACT = {
    'row_unit': '每个面板、UTC 时刻、站点、路段和掩码组的一个状态键。',
    'label_origin': '合法的未遮盖历史记录给出车速与流量真值。',
    'test_visibility': '开发评分输入在 /development。训练使用 11 月 12–18 日及用于路段排序的 6 月 1 日数据，'
                       '目标期为 11 月 19–30 日。队列输入截至 T。',
    'score_aggregation': '开发 S_state 先按面板计算，再在走廊内和走廊间各取等权均值。',
    'runtime_constraints': '离线冷启 replay.py，保留 state、queue、odme，返回全部键并满足队列前缀不变性。',
}
TRAFFIC_RUNTIME = (
    'For training, use the assigned H100 and /python-env/bin/python (PyTorch/CUDA) when provisioned. '
    'Both the development scorer and the official judge run /candidate/replay.py on the locked CPU '
    'python3.10 (traffic-judge-py310) without CUDA or PyTorch. Export neural models as ONNX or portable lightweight '
    'weights and implement CPU inference using dependencies available in the locked judge environment.'
)


def ingest(work, line):
    path = local_path(work, 'RETURN.json')
    require(path.is_file() and path.stat().st_size <= MAX_REQUEST, 'RETURN.json must be a small regular file')
    request = json.loads(path.read_bytes())
    require(isinstance(request, dict) and request.get('line_id') == line and request.get('entry') == 'replay.py',
            'RETURN.json must bind the current Host line and replay.py')
    return request


def salvage_return(tools, line, turn, turn_started_ns):
    """Score a fresh return even when the native process stopped before its terminal event."""
    salvage = turn['status'] != 'ok'
    try:
        if (tools.work / 'RETURN.json').lstat().st_mtime_ns <= turn_started_ns:
            return None
        request = ingest(tools.work, line)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        return tools.ingest_error(turn['execution_id'], str(exc), salvage=salvage)
    return tools.evaluate(request, line=line, execution_id=turn['execution_id'], salvage=salvage)


def copy_seed(source, destination):
    copy_artifact(source, destination)
    for path in (destination, *destination.rglob('*')):
        path.chmod(path.stat().st_mode | stat.S_IWUSR)


def read_inventory(path, *, allow_empty=False):
    values = json.loads(path.read_bytes())
    require(isinstance(values, list) and (allow_empty or values) and
            all(isinstance(value, str) and value.strip() for value in values),
            'Host Codex tool inventory must be a JSON array of tool names')
    require(not any(map(disabled_tool, values)), 'Codex inventory contains a disabled tool')
    return values


def preflight_inventory(path, socket):
    try:
        values = read_inventory(path, allow_empty=True)
        if not values:
            producer = read_object(path.with_suffix('.producer.json'), 'Codex tool inventory producer')
            require(producer.get('socket') == str(socket.resolve()), 'Codex tool inventory belongs to another relay')
    except (OSError, ValueError) as exc:
        raise ValueError('Unreadable or invalid Host Codex tool inventory') from exc


def traffic_limits(args):
    defaults = ResourceLimits() if args.dry_run else ResourceLimits(cpu_cores=16, memory_gib=64, shm_gib=16, root_gib=16)
    overrides = {key: getattr(args, key) for key in ('cpu_cores', 'memory_gib', 'root_gib', 'shm_gib')
                 if getattr(args, key) is not None}
    return ResourceLimits(**{**vars(defaults), **overrides})


def traffic_preset(args, site):
    groups = (*args.extension_group, *(('host-tools',) if args.session_mode == 'stream' else ()))
    return PiPreset(tabular=args.tabular, runtimes=site.runtimes, competition_root=site.competition_skills,
                    competition_skills=tuple(dict.fromkeys(args.competition_skill or ('comp-timeseries-control',))),
                    extension_groups=tuple(dict.fromkeys(groups)))


def run(args, site, root):
    require(args.session_mode != 'stream' or args.executor == 'pi', 'stream mode requires Pi')
    require(traffic_scratch(root, site.case, (site.disk4, *site.aliases)),
            'run directory must be in gen2-runs or outside the sealed case')
    require(args.budget_seconds > args.replay_window_seconds > 0 and args.turn_seconds > 0,
            'budget must exceed the positive replay window and turn time must be positive')
    policy = GpuPolicy(args.gpu_policy, args.gpu_index, args.cuda_root)
    require(not args.dry_run or policy.policy == 'cpu_only', 'dry-run requires cpu_only')
    require(policy.index is None or site.hostname == args.preferred_gpu_host,
            'run single-GPU research directly on the preferred host')
    if not args.dry_run:
        require(args.model and args.gateway_socket and args.gateway_socket.is_socket(),
                'production requires a model and a dedicated Host model socket')
        if args.executor == 'codex':
            require(args.codex_tools_json is not None, 'production Codex requires the Host gateway tool inventory path')
            preflight_inventory(args.codex_tools_json, args.gateway_socket)

    resume = getattr(args, 'resume_run_dir', None) is not None
    if resume:
        require(root.is_dir(), 'resume requires an existing run directory')
    else:
        if root.parent == site.case / RUNS_SUBDIR:
            root.parent.mkdir(mode=0o700, exist_ok=True)
        root.mkdir(mode=0o700)
    with locked(root / '.driver.lock'):
        if resume:
            state = RunState.load(root)
        else:
            started_at = time.time()
            deadline = Deadline(started_at + args.budget_seconds, seal_window=args.replay_window_seconds)
            state = RunState.start(root, deadline, started_at=started_at, budget_seconds=args.budget_seconds,
                                   driver=driver_settings(args))
            write_json(root / 'RUN_DEADLINE.json', dict(started_at=started_at, research_end_at=deadline.freeze_at,
                                                       end_at=deadline.run_end, budget_seconds=args.budget_seconds,
                                                       replay_window_seconds=deadline.seal_window))
        args.run_state = state
        args.budget_seconds, args.replay_window_seconds = state.data['budget_seconds'], state.deadline.seal_window
        handoff = HostHandoff(root, site.hostname, policy.index, shared_root=site.disk4,
                              url=getattr(args, 'cluster_machine_url', COCKPIT), supervised=getattr(args, 'cluster_supervised', False))
        args.handoff = handoff if getattr(args, 'cluster_handoff', False) else None
        arrival = handoff.arrival(state.data['session_id'], policy.index) if resume else None
        try:
            with GpuSwitch(policy.index, site.hostname, claim_idle=arrival is not None, check_reservations=True) as gpu, run_scratch(state.data['run_id']) as scratch:
                if arrival:
                    state.update(handoff_notice=handoff_notice(arrival))
                    handoff.path.unlink()
                state.update(hostname=site.hostname, gpu_index=gpu.index, local_runtime={
                    name: str(value) for name in ('python_env', 'cuda_root')
                    if (value := getattr(args, name, None)) is not None})
                return run_traffic(args, site, root, state.deadline, scratch, policy, gpu)
        except TargetBusy:
            return TARGET_BUSY_EXIT


def run_traffic(args, site, root, deadline, scratch, policy, gpu):
    started = time.monotonic()
    stream = args.session_mode == 'stream'
    work = root / 'work'
    work.mkdir(exist_ok=True)
    state = args.run_state
    lock, opening, trust, split = case_inputs(site.case)
    limits, preset = traffic_limits(args), traffic_preset(args, site)
    judge = TrafficJudge(lock, python=args.judge_python, resources=limits, gpu_index=lambda: gpu.index)
    brief_dir = root / 'briefs'
    metadata = brief_dir / 'ERROR_IDS.json'
    if metadata.is_file() and (root / 'development/GEN2_JUDGE.json').is_file():
        evaluator = judge.development(root / 'development', resume=True)
        briefs = json.loads(metadata.read_bytes())
    else:
        with native_limit(deadline.freeze_at - time.time()):
            evaluator = judge.development(root / 'development', resume=True)
            briefs = write_briefs(brief_dir, shared_residuals(site.case),
                                  source='共用合法历史的 2030-11 掩码日，使用前一日同站同时刻速度作残差对照。',
                                  data_contract=DATA_CONTRACT,
                                  guidance='先用同一时序切分检查主件的误差。保留队列前缀不变性并验证 ODME 入口。' +
                                  (' 表格特征拟合和目标编码只读训练期。' if preset.tabular else ''))
            write_json(metadata, sorted(briefs))
    mounts = {'briefs': brief_dir, 'development': root / 'development/data'}
    if args.executor == 'codex':
        mounts['codex-bin'] = root / 'codex-bin'
        if not mounts['codex-bin'].is_file():
            stage_codex(root, args.codex_bin)
    relay_audit = root / 'model-relay.jsonl' if args.dry_run else (
        args.relay_audit_log or args.gateway_socket.with_suffix('.relay.jsonl'))
    launch = LaunchConfig(args.auth_mode, preferred_gpu_host=args.preferred_gpu_host, executor=args.executor,
                          turn_seconds=None if stream else args.turn_seconds, gpu_policy=policy, require_judge_probe=True,
                          pi_preset=preset, python_env=args.python_env, resources=limits, runtime_contract=TRAFFIC_RUNTIME,
                          distinct_seat_families=False)
    host = Host(root / 'host', lock, evaluator, split, deadline, opening=opening, launch_config=launch,
                error_ids=briefs, research_refs={}, min_effect=.001, budget_seconds=args.budget_seconds,
                split_options={'max_rows': 2000, 'target_cols': ['date', 'timestamp']}, extra_mounts=mounts,
                mount_aliases=(site.disk4, *site.aliases), ops_config=OpsConfig(relay_path=relay_audit,
                online_tools=tuple(args.enable_host_tool), wheelhouse=args.wheelhouse, allowed_wheels=tuple(args.allowed_wheel)),
                run_state=state, env_root=scratch.parent / (scratch.name + '-env'))
    with closing(host.ledger.ownership):
        if not host.ledger.of('final'):
            seed, checked = prepare_seed(host, judge, work, opening, trust)
            reserve = 30 if args.dry_run else max(60, 1.5 * (seed['seconds'] + checked['seconds']))
            tools = HostToolsServer(host, judge, work, brief_dir, reserve, seed, started=started, gpu=gpu, handoff=args.handoff)
            if host.remaining() > reserve:
                host.ops.restore_env()
            try:
                if host.remaining() > reserve:
                    with tempfile.TemporaryDirectory(prefix='gen2-traffic-relay-') as directory:
                        completed = traffic_research(args, root, scratch, tools, Path(directory), relay_audit)
                    if completed == HANDOFF_EXIT:
                        host.ops.finish_round()
                        return HANDOFF_EXIT
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                if args.dry_run:
                    raise
                host.ledger.log('driver_error', error_code=type(error).__name__)
        seal = host.closeout()
        require(seal is not None, 'No verified Traffic candidate could be sealed')
        errors = host.ledger.of('driver_error')
        return {'host': site.hostname, 'gpu_policy': policy.policy, 'gpu_index': gpu.index, 'auth_mode': args.auth_mode,
                'executor': args.executor, 'dry_run': args.dry_run, 'session_mode': args.session_mode,
                'development_s_state': seal['selected_primary_score'], 'research_error': errors[-1]['error_code'] if errors else None,
                'online_evaluations': sum(row['invocation'] is not None for row in host.ledger.of('candidate_feedback')),
                'research_budget_seconds': args.budget_seconds - args.replay_window_seconds,
                'replay_window_seconds': args.replay_window_seconds, 'turns': len(host.ledger.of('tool')),
                'development_receipts': sum(row['status'] != 'invalid' for row in host.ledger.of('evaluate')),
                'judge_probes': sum(row['mode'] == 'probe' and row['status'] == 'ok' for row in host.ledger.of('judge')),
                'seal_reason': seal['reason'], 'seats': len(seal['seats']), 'seats_why': seal['seats_why'],
                'seat_acceptance': seal['seat_acceptance'], 'run_dir': str(root)}


def prepare_seed(host, judge, work, opening, trust):
    seed = next((row for row in host.records.values() if row['Candidate']['line_id'] == 't0' and row['status'] != 'invalid'), None)
    if seed is None:
        if 't0' not in host.lines:
            host.line('t0')
        if not (work / 't0').exists():
            copy_artifact(opening.t0_artifact, work / 't0')
        seed = host.evaluate(work, {'line_id': 't0', 'artifact': 't0', 'entry': 'replay.py'})
        require(seed['status'] != 'invalid', f"T0 failed development evaluation ({seed['Evidence']['invalid']})")
    checked = next((row for row in host.ledger.of('judge') if row['candidate_id'] == seed['Candidate']['id']
                    and row['mode'] == 'probe' and row['probe_ok']), None)
    if checked is None:
        checked = host.judge(seed['Candidate']['id'], judge, timeout=min(judge_timeout(0), host.remaining()))
    require(checked['probe_ok'] and checked['receipt']['official_rows'] == trust['full_template_rows'],
            'sealed replay rejected T0')
    if not (work / 'candidate').exists():
        copy_seed(opening.t0_artifact, work / 'candidate')
    return seed, checked


def traffic_research(args, root, scratch, tools, directory, relay_audit):
    stream = args.session_mode == 'stream'
    existing = tools.host.run_state.data['session_id']
    socket = directory / 'relay.sock' if args.dry_run else args.gateway_socket

    def fixture_return():
        write_json(tools.work / 'RETURN.json', {'artifact': 'candidate', 'entry': 'replay.py',
                                                'line_id': f'research-{tools.host.ops.invocation}'})

    if args.dry_run:
        steps = [('budget_status', {})] if existing and stream else (
            () if existing else traffic_fixture(tools.work, stream=stream))
        relay = fake_gateway(socket, relay_audit=relay_audit,
                             on_request=None if stream or existing else fixture_return, steps=steps,
                             terminal_text=PI_COMPLETE if stream else None,
                             sequence_start=len(relay_audit.read_bytes().splitlines()) if relay_audit.is_file() else 0)
    else:
        relay = nullcontext()
    online = args.executor == 'pi' and 'host-tools' in tools.host.launch_config.pi_preset.extension_groups
    with relay as hits, (tools.serve() if online else nullcontext()) as tools_socket:
        inventory = (lambda: codex_tools(hits)) if args.dry_run else (lambda: read_inventory(args.codex_tools_json))
        return research(args, root, scratch, socket, tools_socket, tools, inventory)


def research(args, root, scratch, socket, tools_socket, tools, inventory):
    host, work = tools.host, tools.work
    stream = args.session_mode == 'stream'
    model = FIXTURE_MODEL if args.dry_run else args.model
    command = PI_COMMAND if args.executor == 'pi' else CODEX_COMMAND
    state = host.run_state
    session, adapter = (state.data['session_id'] if state else None), None
    resumed = bool(session)
    text = state.data.get('handoff_notice') if state else None
    notice = {'status': 'handoff', 'text': text} if text else None
    telemetry = next(iter(reversed(host.ledger.of('telemetry'))), {'stalled_rounds': 0})
    baseline_input_tokens = None
    session_evaluations = 0

    def restart_stream(tokens, baseline):
        return (tools.gpu.pending is None and
                min(tools.incumbent[2] - session_evaluations, tools.incumbent[3]) >= 2 and
                tokens > 1.5 * baseline and host.remaining() > tools.reserve + 120)

    while host.remaining() > tools.reserve + 5 and not host.ledger.of('final'):
        help_state = host.ops.help.current_unblock(task_id=host.ops.config.task_id)
        if help_state and not help_state['can_resume']:
            time.sleep(min(1, max(0, host.remaining() - tools.reserve)))
            continue
        number = host.ops.invocation
        line = f'research-{number}'
        remaining = host.remaining() - tools.reserve
        if stream and number > 1 and remaining <= 120 and not notice and not resumed:
            break
        timeout = remaining if stream else min(args.turn_seconds, remaining)
        try:
            with native_limit(timeout):
                base = f'sha256:{artifact_hash(work / "candidate")}'
        except (OSError, ValueError):
            base = None
        if adapter is None:
            baseline_input_tokens = None
            session_evaluations = tools.incumbent[2]
            adapter = NativeExecutor(args.executor, root / 'native',
                                     tool_inventory=inventory if args.executor == 'codex' else None,
                                     restart_stream=restart_stream if stream else None,
                                     interrupt=lambda: tools.online.restart_at is not None and
                                     time.monotonic() >= tools.online.restart_at)
        execution_id = uuid4().hex
        timeout = min(timeout, host.remaining() - tools.reserve)
        if timeout <= 0:
            break
        prompt = research_prompt(line, remaining, timeout, telemetry, tools_socket, stream, notice)
        if resumed:
            prompt += '\n\nResume the original research session in the preserved /work workspace.'
        role = RoleSpec('traffic research', prompt, command, model, timeout, pi_api=args.pi_api)
        if session and not hasattr(adapter, 'box'):
            role = replace(role, skills=host.pi_skills, extensions=host.pi_extensions)
            session_config = host.sandbox_config(work, Path(state.data['private_state']), socket,
                                                 tools_socket=tools_socket, scratch=scratch)
            adapter.restore(session, role, session_config)
        if state:
            state.update(workspace_base=base)
        tools.begin_turn(execution_id, adapter, timeout, base)
        turn_started_ns = time.time_ns()
        original = tools.incumbent[0]
        try:
            if session:
                turn = host.resume(adapter, session, prompt, timeout=timeout, execution_id=execution_id)
            else:
                turn = host.launch(adapter, role,
                                   host.sandbox_config(work, root / f'state-{execution_id}', socket, tools_socket=tools_socket,
                                                       scratch=scratch), execution_id=execution_id)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError):
            logged = host.ledger.of('tool')
            if logged and logged[-1]['execution_id'] == execution_id:
                salvage_return(tools, line, logged[-1], turn_started_ns)
            raise
        finally:
            tools.end_turn()
        session = turn.get('session_id') or session
        if notice and notice['status'] == 'handoff' and turn['status'] == 'ok':
            state.update(handoff_notice=None)
        notice = None
        feedback = salvage_return(tools, line, turn, turn_started_ns)
        if feedback is None:
            feedback = next((row for row in reversed(host.ledger.of('candidate_feedback'))
                             if row['execution_id'] == execution_id), None)
        improved = tools.incumbent[0] != original
        telemetry = turn_telemetry(telemetry['stalled_rounds'], turn, feedback, improved=improved,
                                   baseline_input_tokens=baseline_input_tokens)
        baseline_input_tokens = telemetry.get('baseline_input_tokens', baseline_input_tokens)
        host.ledger.log('telemetry', execution_id=execution_id, **telemetry)
        if tools.handoff and tools.handoff.pending:
            request = tools.handoff.write_request(session, tools.gpu.index)
            host.ledger.log('cluster_handoff', execution_id=execution_id, **request)
            return HANDOFF_EXIT
        if tools.online.restart_at is not None and session:
            notice = {'status': 'restarted'}
            continue
        notice = tools.gpu.advance()
        if notice:
            host.ledger.log('gpu_switch', execution_id=execution_id, session_id=session, **notice)
            if notice['status'] == 'switched':
                adapter.bind_gpu(notice['new_gpu_index'])
                if state:
                    state.update(gpu_index=notice['new_gpu_index'])
            if session:
                continue
        if turn.get('reason') == 'cold_restart':
            host.ledger.log('cold_restart', **telemetry)
            session = None
        elif (not stream or turn['status'] != 'ok') and host.cold_restart(telemetry):
            session = None
        if not session:
            if state:
                state.clear_session()
            adapter = None
        if args.dry_run:
            scored = [row for row in host.ledger.of('candidate_feedback') if row.get('probe_ok')]
            require((resumed or len(scored) == (2 if stream else 1)) and session and (not stream or turn['research_complete']),
                    'dry-run did not complete the fixture evaluations')
            break
        if stream and turn.get('research_complete'):
            break


def research_prompt(line, remaining, timeout, telemetry, online, stream, notice):
    instructions = [f'You have {remaining:.0f} seconds of research time and {timeout:.0f} seconds in this invocation.']
    if online:
        instructions.append('Call evaluate_candidate when an artifact is ready, and budget_status to check time and GPU contention. '
                            'On contention or OOM, checkpoint to /work or /scratch, call request_gpu_switch, '
                            'then finish the response so the Host can resume the session on the reserved card.')
    if stream:
        instructions.append('If more than 15 minutes remain and there is room to improve, keep iterating, '
                            'using CPU when GPUs are busy.')
        instructions.append(f'Work until under two minutes remain or the useful lines are tested. End with {PI_COMPLETE} when done.')
    if notice:
        if notice['status'] == 'handoff':
            instructions.append(notice['text'])
        elif notice['status'] == 'restarted':
            instructions.append('Continue with the updated Host environment or help response.')
        elif notice['status'] == 'switched':
            instructions.append(f"The Host switched from GPU {notice['old_gpu_index']} to GPU {notice['new_gpu_index']}. "
                                'Resume training from /work or /scratch if needed.')
        else:
            instructions.append(f"The reserved replacement became busy. You are still on GPU {notice['old_gpu_index']}.")
    return (
        'Improve Task 1 TrafficFlowBench S_state on chronological development data. '
        'Read /CANDIDATE_CONTRACT, /briefs/DEV_BRIEF.md and /briefs/GM_MEMO.md. Start from /work/candidate. '
        'Legal history is in /inputs and the scoring input view is /development. Preserve state, queue and odme replay. '
        f'{" ".join(instructions)} If returning a candidate, write /work/RETURN.json with line_id {line!r}, '
        'a workspace-relative artifact directory and entry replay.py. An evaluation includes the development score '
        'and a single-window queue probe. Optional error_id, competing_explanation and revisit_when record what you tested. '
        f'Previous turn {json.dumps(telemetry, ensure_ascii=False)}'
    )


DRIVER_SETTINGS = (
    'auth_mode', 'executor', 'session_mode', 'model', 'pi_api', 'dry_run', 'gpu_policy', 'turn_seconds',
    'cpu_cores', 'memory_gib', 'root_gib', 'shm_gib', 'tabular', 'competition_skill', 'extension_group',
    'enable_host_tool', 'wheelhouse', 'allowed_wheel', 'case_dir', 'runtimes', 'competition_skills', 'judge_python',
    'relay_audit_log',
)
DRIVER_PATHS = {'case_dir', 'runtimes', 'competition_skills', 'judge_python', 'relay_audit_log', 'wheelhouse'}


def driver_settings(args):
    return {name: (str(value) if isinstance(value, Path) else value) for name in DRIVER_SETTINGS
            if (value := getattr(args, name, None)) is not None}


def recover_driver_settings(args, state):
    for name, value in state.data['driver'].items():
        if name != 'relay_audit_log' or args.relay_audit_log is None:
            setattr(args, name, Path(value) if name in DRIVER_PATHS else value)
    expected_host = args.hostname or state.data.get('hostname')
    if expected_host == state.data.get('hostname'):
        for name, value in state.data.get('local_runtime', {}).items():
            if getattr(args, name) is None:
                setattr(args, name, Path(value))
        if args.gpu_index is None:
            args.gpu_index = state.data.get('gpu_index')
    if expected_host:
        args.hostname = expected_host
    if args.gpu_index is not None:
        args.preferred_gpu_host = expected_host


def main():
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    parser = argparse.ArgumentParser(description=__doc__)
    add_site_arguments(parser)
    parser.add_argument('--auth-mode', choices=('subscription', 'gateway'), default='gateway')
    parser.add_argument('--executor', choices=('codex', 'pi'), default='pi')
    parser.add_argument('--pi-api', choices=PI_APIS)
    parser.add_argument('--model')
    parser.add_argument('--budget-seconds', type=int)
    parser.add_argument('--replay-window-seconds', type=int)
    parser.add_argument('--session-mode', choices=('stream', 'turns'), help='Defaults to stream for Pi and turns for Codex')
    parser.add_argument('--turn-seconds', type=int, default=900)
    parser.add_argument('--gpu-policy', choices=('cpu_only', 'single_gpu_passthrough'), default='cpu_only')
    parser.add_argument('--gpu-index', type=int)
    parser.add_argument('--cuda-root', type=Path, help='Optional read-only CUDA toolkit directory')
    parser.add_argument('--preferred-gpu-host', default='gpu52')
    parser.add_argument('--cpu-cores', type=int)
    parser.add_argument('--memory-gib', type=int)
    parser.add_argument('--shm-gib', type=int)
    parser.add_argument('--root-gib', type=int)
    parser.add_argument('--competition-skill', action='append', choices=COMPETITION_SKILLS)
    parser.add_argument('--tabular', action='store_true')
    parser.add_argument('--extension-group', action='append', choices=tuple(EXTENSION_GROUPS), default=[])
    parser.add_argument('--gateway-socket', type=Path, help='Trusted Unix model relay for the selected auth mode')
    parser.add_argument('--relay-audit-log', type=Path, help='Audit JSONL for the dedicated relay, defaults to SOCKET.relay.jsonl')
    parser.add_argument('--codex-bin', type=Path, help='Standalone Codex executable')
    parser.add_argument('--codex-tools-json', type=Path, help='Tool inventory JSON maintained by the trusted model relay')
    parser.add_argument('--judge-python', type=Path, default=SYSTEM_PYTHON)
    parser.add_argument('--python-env', type=Path, help='Approved read-only research venv for the Host interpreter')
    directories = parser.add_mutually_exclusive_group()
    directories.add_argument('--run-dir', type=Path, help='Fresh output directory (production defaults to CASE/gen2-runs/)')
    directories.add_argument('--resume-run-dir', type=Path, help='Resume an existing run with its original wall clock')
    parser.add_argument('--cluster-handoff', action='store_true', help='Allow a supervisor to resume on another machine')
    parser.add_argument('--cluster-machine-url', default=COCKPIT)
    parser.add_argument('--cluster-supervised', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--enable-host-tool', choices=('install_packages', 'request_help'), action='append', default=[])
    parser.add_argument('--wheelhouse', type=Path, help='Host-approved offline wheels directory')
    parser.add_argument('--allowed-wheel', action='append', default=[], help='Allow one wheel basename from the wheelhouse')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.resume_run_dir is not None:
        try:
            state = RunState.load(args.resume_run_dir)
            recover_driver_settings(args, state)
        except (OSError, ValueError) as error:
            parser.exit(1, f'Traffic resume failed: {error}\n')
    args.session_mode = args.session_mode or ('stream' if args.executor == 'pi' else 'turns')
    args.pi_api = args.pi_api or ('openai-responses' if args.dry_run and args.session_mode == 'stream' else PI_APIS[0])
    if args.budget_seconds is None:
        args.budget_seconds = 600 if args.dry_run else 5400
    if args.replay_window_seconds is None:
        args.replay_window_seconds = 60 if args.dry_run else 900
    try:
        site = site_from_args(args)
        if args.resume_run_dir is not None:
            args.run_dir = args.resume_run_dir
        if not args.dry_run and args.run_dir is None:
            args.run_dir = site.case / RUNS_SUBDIR / f'{time.strftime("%Y%m%d-%H%M%S")}-{uuid4().hex[:8]}'
        if args.run_dir is None:
            with tempfile.TemporaryDirectory(prefix='gen2-traffic-run-') as folder:
                result = run(args, site, Path(folder) / 'run')
                result.pop('run_dir')
        else:
            result = run(args, site, args.run_dir.resolve())
    except (OSError, ValueError, TimeoutError, subprocess.SubprocessError) as error:
        parser.exit(1, f'Traffic launch failed: {error if isinstance(error, ValueError) else type(error).__name__}\n')
    if type(result) is int:
        return result
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
