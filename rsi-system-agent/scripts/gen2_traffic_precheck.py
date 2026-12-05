#!/usr/bin/env python3
"""TrafficFlowBench CPU precheck with a localhost gateway and external scratch outputs."""
from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stderr
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'integrations'), str(REPO)]

from gen2_harness.briefs import write_briefs
from gen2_harness.contracts import (
    Evaluator, Evidence, LaunchConfig, artifact_hash, copy_artifact, digest,
)
from gen2_harness.executor import CODEX_COMMAND, PI_COMMAND, NativeExecutor, RoleSpec
from gen2_harness.gates import Deadline, require
from gen2_harness.hooks import record_submission
from gen2_harness.host_loop import Host
from gen2_harness.presets import DISK4, DISK4_ALIAS, add_site_arguments, site_from_args
from gen2_harness.sandbox import MountPolicy, Sandbox
from scripts.gen2_native_precheck import (
    FIXTURE_MODEL, HTTP_400_PROMPT, NATIVE_PROMPTS, codex_tools, fake_gateway, resumed_context, stage_runtimes,
)
from scripts.gen2_traffic_judge import SCORER, SYSTEM_PYTHON, TrafficJudge, case_inputs, shared_residuals
from scripts.run_outer_u_v3 import parse_args as parse_arm_a

ARM_A_HOST = Path('/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host')
ARM_A_ENTRY = Path('scripts/run_outer_u_v3.py')
ARM_A_ORIGINAL_SHA = 'ce6b48321a6811fa0c56a37558e68cb81e7d0bd3ca0c96485732e3e6b572c99e'
TRAFFIC = '2026-ieee-big-data-traffic-flow-bench'


def check_arm_a(argv, case, policy, arm_a_host=ARM_A_HOST):
    require(isinstance(argv, list) and all(isinstance(arg, str) for arg in argv) and len(argv) >= 4,
            'Arm A command must be a JSON argv array')
    require(bool(shutil.which(argv[0])) and re.fullmatch(r'python[0-9.]*', Path(argv[0]).name),
            'Arm A command must start with a Python interpreter')
    entry = Path(argv[1]).resolve()
    current = REPO / ARM_A_ENTRY
    require(argv[2] == 'run' and entry.name == current.name and entry.is_file() and
            (entry.read_bytes() == current.read_bytes() or digest(entry) == ARM_A_ORIGINAL_SHA),
            'Arm A must invoke the pinned legacy Outer U run entry')
    legacy = Path('integrations/kaggle-auto/outer_u_v3.py')
    implementation = entry.parents[1] / legacy
    require(implementation.is_file() and implementation.read_bytes() == (REPO / legacy).read_bytes(),
            'Arm A Outer U implementation differs from the pinned version')
    try:
        with redirect_stderr(io.StringIO()):
            args = parse_arm_a(argv[2:])
    except SystemExit as exc:
        raise ValueError('Arm A arguments do not parse with the legacy entry') from exc

    mounts = MountPolicy.replay(case, policy)
    endpoints = [row for row in policy['model_gateway_endpoints'] if row['port'] == args.gateway_port]
    require(not args.offline and not policy['u'].get('offline_stub'), 'Arm A cannot use the offline stub')
    require(args.auth_mode == 'gateway' and args.executor == 'codex' and args.model.strip() and
            len(endpoints) == 1 and args.host_env_file is None, 'Arm A gateway differs from the sealed replay policy')
    require(args.public_hosts == ','.join(policy['u']['public_hosts_cli']) and
            args.enable_host_mcp == policy['u'].get('host_mcp', False) and
            args.enable_web_research_mcp == policy['u'].get('web_research_mcp', False),
            'Arm A tools differ from the sealed replay policy')
    require(args.competition == TRAFFIC and args.host_source is not None and
            args.host_source.resolve() == arm_a_host.resolve() and args.baseline_dir.resolve() == mounts.readonly['t0_baseline'],
            'Arm A Host source or baseline differs from the replay plan')
    require(all(getattr(args, name) is None for name in ('run_dir', 'next_run_dir', 'base_launch_spec', 'prior_tree',
                'late_lb_json', 'holdout_fingerprints', 'host_python', 'agent_python')),
            'Arm A flags override the sealed replay inputs or runtime')
    for flag, actual, expected in (('readonly-path', args.readonly_path, mounts.readonly.values()),
                                   ('forbidden-root', args.forbidden_root, mounts.forbidden)):
        paths = [Path(value) for value in actual]
        require(all(path.is_absolute() for path in paths) and
                sorted(str(path.resolve()) for path in paths) == sorted(str(path.resolve()) for path in expected),
                f'Arm A {flag} differs from the sealed replay policy')
    return dict(status='static_verified', entry='run_outer_u_v3.py run', executor=args.executor, model=args.model,
                auth_mode=args.auth_mode, host_source=str(arm_a_host), gateway_port=args.gateway_port,
                gateway_endpoint=endpoints[0], offline_stub=False)


def arm_a_plan(case, root, policy, arm_a_host=ARM_A_HOST):
    mounts = MountPolicy.replay(case, policy)
    argv = [sys.executable, str(REPO / ARM_A_ENTRY), 'run', '--competition', TRAFFIC,
            '--round-id', 'gen2-replay-a', '--evidence-rev', 'development', '--out-dir', str(root / 'arm-a'),
            '--u-workspace', str(root / 'arm-a-u'), '--baseline-dir', str(mounts.readonly['t0_baseline']),
            '--host-source', str(arm_a_host), '--auth-mode', 'gateway',
            '--gateway-port', str(policy['model_gateway_endpoints'][0]['port']),
            '--public-hosts', ','.join(policy['u']['public_hosts_cli']), '--no-host-mcp', '--no-web-research-mcp',
            '--executor', 'codex', '--model', 'gpt-6.2-astra']
    for flag, paths in (('--readonly-path', mounts.readonly.values()), ('--forbidden-root', mounts.forbidden)):
        for path in paths:
            argv.extend((flag, str(path)))
    return argv


def mock_evaluator():
    operators = {'Add': ('linear', 'offset'), 'Mult': ('nonlinear', 'interaction'), 'Sub': ('linear', 'subtraction'),
                 'FloorDiv': ('quantized', 'bucket'), 'Div': ('ratio', 'division')}

    def classify(path):
        if (path / 'model').exists():
            return 'residual-tree', 'tree'
        expression = ast.parse((path / 'replay.py').read_text()).body[0].body[0].value
        return operators[type(expression.op).__name__]

    def measure(path, parent, entry, mode):
        mechanism = classify(path)[1]
        if mechanism == 'division':
            raise OSError('synthetic evaluator worker failure')
        scores = {'tree': (.50, .50), 'offset': (.55, .53), 'interaction': (.52, .51),
                  'subtraction': (.48, .49), 'bucket': (None, .60)}
        interval = (.014, .026) if mechanism == 'interaction' and mode == 're-measure' else None
        target, proxy = scores[mechanism]
        return Evidence(target=target, proxy=proxy, interval=interval, exact=parent is not None and mechanism != 'interaction',
                        ruler=('synthetic-target' if target is not None else 'synthetic-proxy') if parent else None,
                        parent_sha256=artifact_hash(parent) if parent else None, diagnostic='offline fixture')

    return Evaluator(SCORER, measure, classify, target_ruler='synthetic-target', proxy_ruler='synthetic-proxy',
                     source='synthetic')


def denied(action, expected):
    try:
        action()
    except ValueError as exc:
        require(expected in str(exc), f'wrong rejection for {expected}')
        return True
    raise ValueError(f'expected rejection: {expected}')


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


def namespace_probe(host, site, root, work, gateway):
    case = site.case
    config = host.sandbox_config(work, root / 'namespace-probe', gateway)
    blocked = [case / 'grader']
    if case.is_relative_to(site.disk4):
        relative = case.relative_to(site.disk4) / 'grader'
        blocked.extend(alias / relative for alias in site.aliases)
    for path in blocked:
        if path != blocked[0]:
            require(path.is_dir(), 'declared disk4 alias lacks the sealed case')
        for source in (path, path.parent):
            denied(lambda: Sandbox(replace(config, readonly={**config.readonly, 'blocked': source})), 'protected paths')
    box = Sandbox(config, protected=(host.root,))
    probe = box.selfcheck(sentinels={'/fixtures/sentinel.txt': 'synthetic allowed sentinel',
                                    **{str(path / 'VALIDATION_LOCK.json'): None for path in blocked}})
    process = box.run(['/usr/bin/python3', '-I', '-B', '-c', MULTIPROCESS_PROBE], timeout=15)
    require(process.returncode == 0, 'multiprocessing namespace probe failed')
    pi = box.run([*PI_COMMAND, '--version'], timeout=15)
    require(pi.returncode == 0 and pi.stdout.decode().strip() == '1.8.0', 'read-only Pi namespace probe failed')
    mounts = subprocess.check_output(['findmnt', '-J', '-T', str(site.disk4), '-o', 'TARGET,FSTYPE'], text=True)
    multiprocessing = json.loads(process.stdout)
    require(not box.resource_policy.get('cpu_affinity_locked') or multiprocessing['affinity_locked'],
            'sandbox CPU affinity cap is not locked')
    return {'host': site.hostname, 'mount': json.loads(mounts)['filesystems'][0],
            'protected_grader_mounts': [str(path) for path in blocked], 'pi_version': '1.8.0',
            'multiprocessing': multiprocessing, 'resources': box.resource_policy, 'isolation': probe}


def native_probe(host, root, work, socket, hits):
    result = {}
    for engine, command in (('pi', PI_COMMAND), ('codex', CODEX_COMMAND)):
        cfg = host.sandbox_config(work, root / (engine + '-state'), socket)
        inventory = (lambda: codex_tools(hits)) if engine == 'codex' else None
        adapter = NativeExecutor(engine, root / 'native', tool_inventory=inventory)
        receipt = host.launch(adapter, RoleSpec(engine, NATIVE_PROMPTS[0], command, FIXTURE_MODEL, 25), cfg)
        require(receipt['status'] == 'ok', f'{engine} launch failed')
        resumed = host.resume(adapter, receipt['session_id'], NATIVE_PROMPTS[1])
        require(resumed['status'] == 'ok' and resumed_context(hits, engine), f'{engine} native resume failed')
        result[engine] = dict(status='ok', tools=resumed['tools']['effective'])
    invalid = host.launch(NativeExecutor('pi', root / 'native'),
                          RoleSpec('Pi HTTP 400', HTTP_400_PROMPT, PI_COMMAND, FIXTURE_MODEL, 25),
                          host.sandbox_config(work, root / 'pi-http-400', socket))
    require(invalid['status'] == 'invalid' and invalid['exit_code'] == 0, 'Pi exit-zero HTTP 400 was not rejected')
    return result


def run(site, root, *, full_lock, command_file, codex_bin=None, judge_python=SYSTEM_PYTHON):
    case = site.case
    lock, opening, trust, split = case_inputs(case)
    traffic_judge = TrafficJudge(lock, full_lock, judge_python)
    policy = json.loads((case / 'grader/REPLAY_POLICY.json').read_bytes())
    planned = json.loads(command_file.read_bytes()) if command_file else arm_a_plan(case, root, policy, site.arm_a_host)
    arm_a = check_arm_a(planned, case, policy, site.arm_a_host)
    arm_a['offline_stub_rejected'] = denied(lambda: check_arm_a([*planned, '--offline'], case, policy, site.arm_a_host),
                                           'offline stub')
    work, fixtures, brief_root = (root / name for name in ('work', 'fixtures', 'briefs'))
    work.mkdir()
    fixtures.mkdir()
    (fixtures / 'sentinel.txt').write_text('synthetic allowed sentinel')
    briefs = write_briefs(brief_root, shared_residuals(case), source=(
        '每组以 2030-11 最后一个合法掩码日为目标，用前一日同站同时刻速度预测，残差单位 km/h。'))
    primary = next(iter(briefs))
    mounts = {**stage_runtimes(root, codex_bin, site.runtimes), 'briefs': brief_root, 'fixtures': fixtures}
    now = [0]
    host = Host(root / 'host', lock, mock_evaluator(), split, Deadline(7200), opening=opening,
                launch_config=LaunchConfig(auth_mode='gateway'), error_ids=briefs, extra_mounts=mounts,
                research_refs={'interaction-ref': primary}, min_effect=.01, budget_seconds=600 if full_lock else 120,
                clock=lambda: now[0], split_options=dict(max_rows=2000, target_cols=['date', 'timestamp']),
                mount_aliases=(site.disk4, *site.aliases))

    def evaluate(name):
        row = host.evaluate(work, {'artifact': name, 'entry': 'replay.py', 'line_id': name})
        require(row['Candidate'] is not None, f'{name} did not yield a frozen artifact')
        return row

    host.line('T0')
    copy_artifact(opening.t0_artifact, work / 'T0')
    seed = evaluate('T0')
    require(seed['status'] != 'invalid', 'T0 evidence failed')
    t0 = seed['Candidate']['id']

    socket = root / 'relay.sock'
    with fake_gateway(socket) as hits:
        isolation = namespace_probe(host, site, root, work, socket)
        native = native_probe(host, root, work, socket, hits)
    require(len(hits) == 5, 'native fixture did not make the agreed five localhost model requests')

    host.line('replay-check', parent=t0, error_id=primary)
    copy_artifact(opening.t0_artifact, work / 'replay-check')
    replay_entry = work / 'replay-check/replay.py'
    mode = replay_entry.stat().st_mode
    replay_entry.chmod(mode | 0o200)
    with replay_entry.open('a') as candidate:
        candidate.write('\n# Gen2 candidate replay probe\n')
    replay_entry.chmod(mode)
    replay_candidate = evaluate('replay-check')['Candidate']['id']
    judge = host.judge(replay_candidate, traffic_judge, timeout=480 if full_lock else 55)
    require(judge['status'] == 'ok' and judge['receipt']['official_rows'] == trust['full_template_rows'],
            f"sealed judge probe failed ({judge['reason']})")

    expressions = {'stable': 'x+1', 'diverse': 'x*x', 'refuted': 'x-1', 'proxy': 'x//2', 'invalid': 'x/0'}
    for line, expression in expressions.items():
        host.line(line, parent=t0, error_id=primary, origin='public' if line == 'stable' else 'internal',
                  source='mock public control' if line == 'stable' else None, ablation=line == 'diverse',
                  refs=[{'id': 'interaction-ref', 'error_id': primary}] if line == 'diverse' else [])
        (work / line).mkdir()
        (work / line / 'replay.py').write_text(f'def solution(x):\n    return {expression}\n')
    results = {line: evaluate(line) for line in expressions}
    require([row['status'] for row in results.values()] == ['promising', 'inconclusive', 'refuted', 'promising', 'invalid'],
            'synthetic evidence classification failed')
    ids = {line: row['Candidate']['id'] for line, row in results.items()}
    improved = host.remeasure(ids['diverse'], if_positive='reserve diverse seat', if_negative='continue with T0')
    require(improved['status'] == 'promising' and improved['Artifact'] == results['diverse']['Artifact'],
            're-measurement changed the frozen artifact')
    forged = host.evaluate(work, {'artifact': 'stable', 'entry': 'replay.py', 'line_id': 'stable', 'official_score': 1})
    require(forged['Evidence']['invalid'] == 'contract', 'forged score was accepted')
    now[0] = host.deadline.freeze_at
    negative = {
        'frozen_research': denied(lambda: host.line('late', parent=t0, error_id=primary), 'research window'),
        'proxy_only': denied(lambda: host.promote(ids['proxy']), 'calibrated proxy'),
        'hash_mismatch': denied(lambda: host.promote(ids['stable'], work / 'diverse'), 'SHA-256 differ'),
    }
    host.promote(ids['stable'])
    host.promote(ids['diverse'])
    seal = host.seal(ids['stable'], ids['diverse'])
    for name in ('stable', 'diverse'):
        record_submission(host.ledger, ids[name], lambda path, identity, send_id: {
            'send_id': send_id, 'receipt_ref': 'mock-receipt-' + name})
    return {'lock_verified': True, 'lock_full_inventory': full_lock, 'arm_a': arm_a,
            'split': {key: host.split_report[key] for key in ('status', 'auc', 'n_train_rows', 'n_test_rows')},
            't0_template_rows_from_sealed_receipt': trust['full_template_rows'],
            'judge_readonly': {key: value for key, value in judge['receipt'].items() if key not in {'identity', 'lock'}},
            'isolation': isolation, 'real_model_calls': 0, 'gpu_jobs': 0, 'kaggle_submissions': 0,
            'fake_gateway_requests': len(hits), 'development_groups': len(briefs),
            'development_cells': sum(row[1] for row in briefs.values()), 'native': native, 'pi_exit_zero_400_rejected': True,
            'synthetic_four_part_receipts': all({'Candidate', 'Artifact', 'Evaluator', 'Evidence'} <= row.keys() and
                                                row['Evaluator']['source'] == 'synthetic' for row in results.values()),
            'synthetic_states': {name: row['status'] for name, row in results.items()}, 'synthetic_remeasure': improved['status'],
            'negative_checks': {**negative, 'forged_score': True}, 'sealed_seats': len(seal['seats']),
            'synthetic_submission_receipts': len(host.ledger.of('submission')),
            'calibration': host.ledger.calibration(t0, host.records), 'canaries': host.ledger.canaries()}


def main():
    # The 2,000-row split check uses the CPU-only sklearn fallback.
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(name, '1')
    parser = argparse.ArgumentParser(description=__doc__)
    add_site_arguments(parser)
    parser.add_argument('--arm-a-command-json', type=Path)
    parser.add_argument('--codex-bin', type=Path, help='Installed Codex binary to copy into isolated scratch')
    parser.add_argument('--judge-python', type=Path, default=SYSTEM_PYTHON, help='Interpreter matching the sealed lock')
    parser.add_argument('--full-lock', action='store_true', help='Verify all sealed data and runtime inventories as well')
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix='gen2-traffic-') as folder:
            result = run(site_from_args(args), Path(folder), full_lock=args.full_lock,
                         command_file=args.arm_a_command_json, codex_bin=args.codex_bin, judge_python=args.judge_python)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'precheck failed: {exc if isinstance(exc, ValueError) else type(exc).__name__}\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
