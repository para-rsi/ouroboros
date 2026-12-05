#!/usr/bin/env python3
"""Run one Gen2 TrafficFlowBench research agent against the sealed replay contract."""
import argparse
from contextlib import nullcontext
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

from gen2_harness.briefs import turn_telemetry, write_briefs
from gen2_harness.budget import native_limit
from gen2_harness.contracts import LaunchConfig, copy_artifact, local_path
from gen2_harness.executor import CODEX_COMMAND, PI_APIS, PI_COMMAND, PI_COMPLETE, NativeExecutor, RoleSpec
from gen2_harness.gates import Deadline, require
from gen2_harness.host_loop import Host
from gen2_harness.host_tools_server import HostToolsServer, MAX_REQUEST
from gen2_harness.ledger import write_json
from gen2_harness.presets import GpuPolicy, PiPreset, add_site_arguments, site_from_args
from scripts.gen2_native_precheck import FIXTURE_MODEL, codex_tools, fake_gateway, stage_codex, traffic_fixture
from scripts.gen2_traffic_judge import RUNS_SUBDIR, SYSTEM_PYTHON, TrafficJudge, case_inputs, shared_residuals, traffic_scratch

DATA_CONTRACT = {
    'row_unit': '每个面板、UTC 时刻、站点、路段和掩码组的一个状态键。',
    'label_origin': '合法的未遮盖历史记录给出车速与流量真值。',
    'test_visibility': '只用截至切点的历史与目标期获准掩码、匝道、路网及输出键。队列输入截至 T。',
    'score_aggregation': '开发 S_state 先按面板计算，再在走廊内和走廊间各取等权均值。',
    'runtime_constraints': '离线冷启 replay.py，保留 state、queue、odme，返回全部键并满足队列前缀不变性。',
}


def ingest(work, line):
    path = local_path(work, 'RETURN.json')
    require(path.is_file() and path.stat().st_size <= MAX_REQUEST, 'RETURN.json must be a small regular file')
    request = json.loads(path.read_bytes())
    require(isinstance(request, dict) and request.get('line_id') == line and request.get('entry') == 'replay.py',
            'RETURN.json must bind the current Host line and replay.py')
    return request


def copy_seed(source, destination):
    copy_artifact(source, destination)
    for path in (destination, *destination.rglob('*')):
        path.chmod(path.stat().st_mode | stat.S_IWUSR)


def run(args, site, root):
    started = time.monotonic()
    stream = args.session_mode == 'stream'
    require(not stream or args.executor == 'pi', 'stream mode requires Pi')
    require(traffic_scratch(root, site.case, (site.disk4, *site.aliases)),
            'run directory must be in gen2-runs or outside the sealed case')
    require(args.budget_seconds > args.replay_window_seconds > 0 and args.turn_seconds > 0,
            'budget must exceed the positive replay window and turn time must be positive')
    gpu = GpuPolicy(args.gpu_policy, args.gpu_index, args.cuda_root)
    require(not args.dry_run or gpu.policy == 'cpu_only', 'dry-run requires cpu_only')
    require(gpu.policy == 'cpu_only' or site.hostname == args.preferred_gpu_host,
            'run single-GPU research directly on the preferred host')
    if not args.dry_run:
        require(args.model and args.gateway_socket and args.gateway_socket.is_socket(),
                'production requires a model and a dedicated Host model socket')
        require(args.executor != 'codex' or args.codex_tools_json,
                'production Codex requires the Host gateway tool inventory path')

    if root.parent == site.case / RUNS_SUBDIR:
        root.parent.mkdir(mode=0o700, exist_ok=True)
    root.mkdir(mode=0o700)
    deadline = Deadline(time.time() + args.budget_seconds, window_seconds=args.replay_window_seconds)
    work = root / 'work'
    work.mkdir()
    lock, opening, trust, split = case_inputs(site.case)
    judge = TrafficJudge(lock, python=args.judge_python)
    with native_limit(deadline.freeze_at - time.time()):
        evaluator = judge.development(root / 'development')
        briefs = write_briefs(root / 'briefs', shared_residuals(site.case),
                              source='共用合法历史的 2030-11 掩码日，使用前一日同站同时刻速度作残差对照。',
                              data_contract=DATA_CONTRACT)
    brief_dir = root / 'briefs'
    mounts = {'briefs': brief_dir}
    if args.executor == 'codex':
        mounts['codex-bin'] = stage_codex(root, args.codex_bin)
    launch = LaunchConfig(args.auth_mode, preferred_gpu_host=args.preferred_gpu_host, executor=args.executor,
                          turn_seconds=None if stream else args.turn_seconds, gpu_policy=gpu, require_judge_probe=True,
                          pi_preset=PiPreset(runtimes=site.runtimes, competition_root=site.competition_skills,
                                             extension_groups=('host-tools',) if stream else ()),
                          python_env=args.python_env)
    host = Host(root / 'host', lock, evaluator, split, deadline, opening=opening, launch_config=launch,
                error_ids=briefs, research_refs={}, min_effect=.001, budget_seconds=args.budget_seconds,
                split_options={'max_rows': 2000, 'target_cols': ['date', 'timestamp']}, extra_mounts=mounts,
                mount_aliases=(site.disk4, *site.aliases))
    host.line('t0')
    copy_artifact(opening.t0_artifact, work / 't0')
    seed = host.evaluate(work, {'line_id': 't0', 'artifact': 't0', 'entry': 'replay.py'})
    require(seed['status'] != 'invalid', f"T0 failed real development evaluation ({seed['Evidence']['invalid']})")
    t0 = seed['Candidate']['id']
    checked = host.judge(t0, judge, timeout=60)
    require(checked['status'] == 'ok' and checked['receipt']['official_rows'] == trust['full_template_rows'],
            'sealed replay rejected T0')
    copy_seed(opening.t0_artifact, work / 'candidate')
    reserve = 30 if args.dry_run else max(25, 1.5 * (seed['seconds'] + checked['seconds']))
    tools = HostToolsServer(host, judge, work, brief_dir, reserve, seed, next(iter(briefs)), started=started)
    socket = root / 'relay.sock' if args.dry_run else args.gateway_socket
    model = FIXTURE_MODEL if args.dry_run else args.model
    command = PI_COMMAND if args.executor == 'pi' else CODEX_COMMAND
    session = adapter = None
    telemetry = {'stalled_rounds': 0}
    baseline_input_tokens = None
    session_evaluations = 0
    line = None

    def fixture_return():
        write_json(work / 'RETURN.json', {'artifact': 'candidate', 'entry': 'replay.py', 'line_id': line})

    def restart_stream(tokens, baseline):
        _, _, completed, stalled = tools.incumbent
        return (min(completed - session_evaluations, stalled) >= 2 and
                tokens > 1.5 * baseline and host.remaining() > reserve + 120)

    def tool_inventory():
        if args.dry_run:
            return codex_tools(hits)
        values = json.loads(args.codex_tools_json.read_bytes())
        require(isinstance(values, list) and all(isinstance(value, str) for value in values),
                'Host Codex tool inventory must be a JSON array of tool names')
        return values

    relay = nullcontext()
    if args.dry_run:
        relay = fake_gateway(socket, on_request=None if stream else fixture_return, relay_audit=root / 'model-relay.jsonl',
                             steps=traffic_fixture(work, stream=stream), terminal_text=PI_COMPLETE if stream else None)
    research_error = None
    try:
        with relay as hits, (tools.serve() if stream else nullcontext()) as tools_socket:
            while host.remaining() > reserve + 5 and not host.ledger.of('final'):
                turn_number = host.ops.invocation
                line = f'research-{turn_number}'
                (work / 'RETURN.json').unlink(missing_ok=True)
                remaining = host.remaining() - reserve
                if stream:
                    if turn_number > 1 and remaining <= 120:
                        break
                    timeout = max(60, remaining)
                    instruction = (
                        f'You have {remaining / 60:.1f} minutes of research time. '
                        'Call evaluate_candidate whenever an artifact is ready for the objective development score and '
                        'queue prefix probe. Call budget_status at any time. Keep working in this session until under '
                        f'two minutes remain or all high-value lines are tested. End with {PI_COMPLETE} when finished. '
                        'If returning without the tool, write '
                    )
                else:
                    host.line(line, parent=tools.incumbent[0], error_id=tools.error_id)
                    timeout = min(args.turn_seconds, remaining)
                    instruction = (f'This turn has turn_budget_seconds={timeout:.0f} and '
                                   f'remaining_research_seconds={remaining:.0f}. Write ')
                prompt = (
                    'Improve Task 1 TrafficFlowBench S_state on the chronological development data. '
                    'Read /CANDIDATE_CONTRACT, /briefs/DEV_BRIEF.md and /briefs/GM_MEMO.md. '
                    'Start from /work/candidate with legal history from /inputs. Preserve state, queue and odme replay. '
                    f'{instruction}/work/RETURN.json with line_id {line!r}, a workspace-relative directory artifact, '
                    'and entry replay.py. The Host compares on public development and checks queue prefix invariance. '
                    'Optional competing_explanation and revisit_when record a rival hypothesis and retry condition. '
                    'For decomposable tasks, oof_path and test_pred_path may name workspace files with shared fold and row keys. '
                    f'Prior objective telemetry {json.dumps(telemetry, ensure_ascii=False)}'
                )
                if session:
                    turn = host.resume(adapter, session, prompt, timeout=timeout)
                else:
                    baseline_input_tokens = None
                    session_evaluations = tools.incumbent[2]
                    adapter = NativeExecutor(args.executor, root / 'native',
                                             tool_inventory=tool_inventory if args.executor == 'codex' else None,
                                             restart_stream=restart_stream if stream else None)
                    turn = host.launch(adapter, RoleSpec('traffic research', prompt, command, model, timeout, pi_api=args.pi_api),
                                       host.sandbox_config(work, root / f'state-{turn_number}', socket, tools_socket=tools_socket))
                session = turn.get('session_id') if turn['status'] == 'ok' else None
                row = None
                diff_path = None
                improved = False
                if (stream and host.remaining() > reserve) or (not stream and session and host.remaining()):
                    try:
                        request = ingest(work, line)
                    except (OSError, ValueError):
                        request = {}
                    if request or not stream:
                        previous = tools.incumbent[0]
                        feedback = tools.evaluate(request, line=line, execution_id=turn['execution_id'] if session else None)
                        row = host.ledger.of('evaluate')[-1]
                        diff_path = feedback['diff_path']
                        improved = previous != tools.incumbent[0]
                telemetry = turn_telemetry(telemetry['stalled_rounds'], turn, row, diff_path=diff_path, improved=improved,
                                           baseline_input_tokens=baseline_input_tokens)
                baseline_input_tokens = telemetry.get('baseline_input_tokens', baseline_input_tokens)
                with host.evaluation_lock:
                    if stream:
                        telemetry.update(tools.budget_status())
                    host.ledger.log('telemetry', **telemetry)
                    if turn.get('reason') == 'cold_restart':
                        host.ledger.log('cold_restart', **telemetry)
                if not stream and session and host.cold_restart(telemetry):
                    session = None
                if args.dry_run:
                    if stream:
                        scored = host.ledger.of('candidate_feedback')
                        require(turn.get('research_complete') and len(scored) == 2 and
                                all(item['judge_status'] == 'ok' for item in scored) and
                                scored[0]['candidate_id'] != scored[1]['candidate_id'],
                                'dry-run did not evaluate two revisions in one completed Pi session')
                    else:
                        require(session and row and row['status'] != 'invalid' and host.ledger.of('judge')[-1]['status'] == 'ok'
                                and host.ledger.of('judge')[-1]['candidate_id'] == row['Candidate']['id'],
                                'dry-run did not ingest, evaluate and judge the native turn return')
                    break
                if stream and turn.get('research_complete'):
                    break
        if args.dry_run:
            require(host.ledger.of('tool'), 'dry-run budget left no time for the native fixture turn')
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        if args.dry_run:
            raise
        research_error = type(error).__name__
        host.ledger.log('driver_error', error_code=research_error)
    finally:
        seal = host.closeout()
    require(seal is not None, 'No verified Traffic candidate could be sealed')
    return {'host': site.hostname, 'gpu_policy': gpu.policy, 'auth_mode': args.auth_mode, 'executor': args.executor,
            'dry_run': args.dry_run, 'session_mode': args.session_mode, 'development_s_state': tools.incumbent[1],
            'research_error': research_error, 'online_evaluations': sum(row['invocation'] is not None
                                                                      for row in host.ledger.of('candidate_feedback')),
            'research_seconds': args.budget_seconds - args.replay_window_seconds,
            'replay_window_seconds': args.replay_window_seconds, 'turns': len(host.ledger.of('tool')),
            'development_receipts': sum(row['status'] != 'invalid' for row in host.ledger.of('evaluate')),
            'judge_probes': sum(row['status'] == 'ok' for row in host.ledger.of('judge')),
            'seal_reason': seal['reason'], 'seats': len(seal['seats']), 'run_dir': str(root)}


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
    parser.add_argument('--gateway-socket', type=Path, help='Trusted Unix model relay for the selected auth mode')
    parser.add_argument('--codex-bin', type=Path, help='Standalone Codex executable')
    parser.add_argument('--codex-tools-json', type=Path, help='Tool inventory JSON maintained by the trusted model relay')
    parser.add_argument('--judge-python', type=Path, default=SYSTEM_PYTHON)
    parser.add_argument('--python-env', type=Path, help='Approved read-only research venv for the Host interpreter')
    parser.add_argument('--run-dir', type=Path, help='Fresh output directory (production defaults to CASE/gen2-runs/)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    args.session_mode = args.session_mode or ('stream' if args.executor == 'pi' else 'turns')
    args.pi_api = args.pi_api or ('openai-responses' if args.dry_run and args.session_mode == 'stream' else PI_APIS[0])
    if args.budget_seconds is None:
        args.budget_seconds = 600 if args.dry_run else 5400
    if args.replay_window_seconds is None:
        args.replay_window_seconds = 60 if args.dry_run else 900
    try:
        site = site_from_args(args)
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
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
