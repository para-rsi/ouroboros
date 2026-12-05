#!/usr/bin/env python3
"""TrafficFlowBench wiring check. All outputs are isolated scratch data, with zero GPU or real model calls."""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from datetime import date, timedelta
import json
import re
import shutil
from pathlib import Path
import socketserver
import subprocess
import sys
import tempfile
import threading

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'integrations'), str(REPO)]

from gen2_harness.briefs import write_briefs
from gen2_harness.contracts import Evaluator, Evidence, copy_artifact, digest
from gen2_harness.executor import NativeExecutor, RoleSpec
from gen2_harness.gates import Deadline, ValidationLock, require
from gen2_harness.hooks import record_submission
from gen2_harness.host_loop import Host
from gen2_harness.sandbox import GATEWAY_URL, Sandbox, SandboxConfig

CASE = Path('/mnt/zt/disk4/rsi-replay-eval-20261205/traffic-flow')
SCORER = 'grader/score_dev.py'

# Runs in the case's locked interpreter as a trusted Host process. The candidate itself
# runs only through the original sealed sandbox. Its outputs go outside the case tree.
JUDGE_PROBE = '''
from pathlib import Path
import json, sys
import pandas as pd
from delivery_validate import receipts
from replay_common import FIXTURES, HISTORY, PRIVATE, QUEUE_KEYS, prediction_keys, sandbox
from seal_case import T0, verify
out = Path(sys.argv[1])
lock = verify(sys.argv[2] == 'full')
_, prior_queue, _ = receipts(PRIVATE / 'runs/T0')
win = next(x for x in json.loads((FIXTURES / 'queue_windows.json').read_text()) if x['split'] == 'validation')
base = FIXTURES / 'queue' / win['window_id']
expected = pd.read_csv(base / 'full/keys.csv', dtype=str)
runs = []
for view in ('full', 'cut'):
    pred = sandbox(T0, base / view, out / view, 'queue', 'queue.csv', 1, out / (view + '.log'),
                   history=FIXTURES / 'queue_history')
    runs.append(prediction_keys(pd.read_csv(pred, dtype=str), expected, QUEUE_KEYS, ['queue_pred'], view))
assert runs[0].queue_pred.equals(runs[1].queue_pred)
print(json.dumps({'score_entry': 'grader/score_dev.py', 'primary': lock['primary'],
      'official_rows': lock['official_delivery']['rows'],
      'queue_cells_checked': len(expected), 'queue_prefix_invariant': True,
      't0_receipt_windows': prior_queue['windows'], 't0_receipt_queue_cells': prior_queue['cells']}))
'''

MOCK_TURN = '''
import json, sys, urllib.request
from pathlib import Path
assert urllib.request.urlopen(sys.argv[1], timeout=3).read() == b'mock relay'
for name, expression in json.loads(sys.stdin.read()).items():
    origin = Path(name)
    origin.mkdir()
    (origin/'replay.py').write_text('def solution(x):\\n    return '+expression+'\\n')
    Path(name+'.json').write_text(json.dumps({'artifact': name, 'entry': 'replay.py', 'line_id': name}))
print(json.dumps({'type': 'thread.started', 'thread_id': '1ef7565a-5ef0-4a8f-91a6-63369ab10000'}))
print(json.dumps({'type': 'turn.completed'}))
'''


def check_arm_a(argv, policy):
    require(isinstance(argv, list) and all(isinstance(arg, str) for arg in argv) and len(argv) >= 4,
            'Arm A command must be a JSON argv array')
    require(bool(shutil.which(argv[0])) and re.fullmatch(r'python[0-9.]*', Path(argv[0]).name),
            'Arm A command must start with a Python interpreter')
    entry = Path(argv[1]).resolve()
    legacy_u = Path('integrations/kaggle-auto/outer_u_v3.py')
    require(argv[2] == 'run' and entry.name == 'run_outer_u_v3.py' and entry.is_file()
            and entry.read_bytes() == (REPO / 'scripts/run_outer_u_v3.py').read_bytes(),
            'Arm A must invoke the pinned legacy Outer U run entry')
    implementation = entry.parents[1] / legacy_u
    require(implementation.is_file() and implementation.read_bytes() == (REPO / legacy_u).read_bytes(),
            'Arm A Outer U implementation differs from the pinned version')
    flags = [arg.partition('=')[0] for arg in argv[3:] if arg.startswith('--')]
    require(not any('--offline'.startswith(flag) for flag in flags), 'Arm A cannot use the offline stub')
    require(not any(flag.startswith('--enable-host') or '--enable-host-mcp'.startswith(flag) or
                    '--host-env-file'.startswith(flag) for flag in flags), 'Arm A must use the replay tool policy')
    guarded = ('--auth-mode', '--gateway-port', '--public-hosts', '--executor', '--model')
    require(not any(flag != exact and exact.startswith(flag) for flag in flags for exact in guarded),
            'Arm A gateway parameters must use full flag names')
    options = {}
    for flag in guarded:
        matches = [i for i, arg in enumerate(argv) if arg == flag or arg.startswith(flag + '=')]
        require(len(matches) == 1, f'Arm A requires exactly one {flag}')
        i = matches[0]
        options[flag] = argv[i].partition('=')[2] if '=' in argv[i] else argv[i + 1] if i + 1 < len(argv) else ''
    ports = {str(row['port']) for row in policy['model_gateway_endpoints']}
    require(options['--auth-mode'] == 'gateway' and options['--gateway-port'] in ports and
            options['--executor'] == 'codex' and options['--model'] and not options['--model'].startswith('--'),
            'Arm A requires a configured replay gateway, Codex and a model')
    require(options['--public-hosts'] == ','.join(policy['u']['public_hosts_cli']) and
            {'--no-host-mcp', '--no-web-research-mcp'} <= set(flags), 'Arm A must disable replay-forbidden tools')
    return {'entry': 'run_outer_u_v3.py run', 'executor': options['--executor'], 'model': options['--model'],
            'auth_mode': 'gateway', 'gateway_port': int(options['--gateway-port']), 'offline_stub': False}


def arm_a_plan(case, root, policy):
    return [sys.executable, str(REPO / 'scripts/run_outer_u_v3.py'), 'run', '--competition', '2026-ieee-big-data-traffic-flow-bench',
            '--round-id', 'gen2-replay-a', '--evidence-rev', 'development', '--out-dir', str(root / 'arm-a'),
            '--u-workspace', str(root / 'arm-a-u'), '--baseline-dir', str(case / 't0_baseline'),
            '--auth-mode', 'gateway', '--gateway-port', str(policy['model_gateway_endpoints'][0]['port']),
            '--public-hosts', ','.join(policy['u']['public_hosts_cli']), '--no-host-mcp', '--no-web-research-mcp',
            '--executor', 'codex', '--model', 'gpt-6.2-astra', '--forbidden-root', str(case / 'grader'),
            '--readonly-path', str(case / 'inputs'), '--readonly-path', str(case / 'T0_START_RECEIPT.json'),
            '--readonly-path', str(case / 'CANDIDATE_CONTRACT.md')]


@contextmanager
def fake_gateway(path):
    connections = []

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            while self.rfile.readline().strip():
                pass
            connections.append('fake_model')
            self.wfile.write(b'HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\nmock relay')

    with socketserver.UnixStreamServer(str(path), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield connections
        finally:
            server.shutdown()
            thread.join()


def shared_residuals(case):
    import pandas as pd

    keys = ['station_id', 'link_id', 'slot']
    observations = []
    for panel in ('D12_I5_S', 'D12_I5_N'):
        train = case / 'inputs/history/corridors' / panel / 'train'
        def load(path, date, columns):
            frame = pd.read_parquet(path / f'synthetic_mainline_{date}.parquet', columns=columns)
            return frame.assign(slot=frame.timestamp.str.slice(11, 19)).drop(columns=['timestamp'])

        raw = train / 'mainline_states/year_month=2030-11'
        fields = ['station_id', 'link_id', 'timestamp', 'speed_kmh']
        for regime in ('R1', 'R2', 'R3'):
            dates = train / 'mainline_states_masked' / f'mask_regime={regime}'
            day = max(dates.glob('synthetic_mainline_2030_11_*.parquet')).stem.removeprefix('synthetic_mainline_')
            previous = date.fromisoformat(day.replace('_', '-')) - timedelta(days=1)
            past = load(raw, previous.strftime('%Y_%m_%d'), fields).rename(columns={'speed_kmh': 'prior_speed'})
            truth = load(raw, day, fields).merge(past, on=keys, validate='one_to_one')
            masks = load(dates, day, fields)
            cells = truth.merge(masks[masks.speed_kmh.isna()][keys], on=keys, validate='one_to_one')
            observations.extend((f'{panel} / {regime} / {day}', residual)
                                for residual in cells.speed_kmh - cells.prior_speed)
    return observations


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
        interval = ((.014, .026) if mode == 're-measure' else (-.010, .030)) if mechanism == 'interaction' else None
        return Evidence(*scores[mechanism], interval=interval, exact=interval is None, diagnostic='offline fixture')

    return Evaluator(SCORER, measure, classify, target_ruler='synthetic-target', proxy_ruler='synthetic-proxy')


def denied(action, expected):
    try:
        action()
    except ValueError as exc:
        require(expected in str(exc), f'wrong rejection for {expected}')
        return True
    raise ValueError(f'expected rejection: {expected}')


def run(case, root, *, full_lock, command_file):
    lock = ValidationLock.open(case / 'grader/VALIDATION_LOCK.json', case, SCORER)
    trust = json.loads((case / 'T0_START_RECEIPT.json').read_text())
    manifest = json.loads((case / 't0_baseline/BUNDLE_MANIFEST.json').read_text())
    require(trust['status'] == 'ready' and trust['package_sha256'] == manifest['package_sha256'] and
            trust['public_snapshot_sha256'] == digest(case / 'inputs/SNAPSHOT_MANIFEST.json') and
            trust['offline_reconstruction_passed'] is True and trust['queue_prefix_invariance_passed'] is True,
            'T0 start receipt and sealed package do not agree')
    judge = root / 'judge'
    judge.mkdir()
    output = subprocess.run([str(case / 'grader/replay-python'), '-B', '-c', JUDGE_PROBE, str(judge),
                             'full' if full_lock else 'quick'], check=True, timeout=240,
                            capture_output=True, text=True, env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8',
                                                                  'HOME': str(judge)}, cwd=judge)
    judge_result = json.loads(output.stdout.splitlines()[-1])
    require(trust['full_template_rows'] == judge_result['official_rows'], 'T0 receipt does not match the official row count')
    policy = json.loads((case / 'grader/REPLAY_POLICY.json').read_text())
    planned = json.loads(command_file.read_text()) if command_file else arm_a_plan(case, root, policy)
    arm_a = check_arm_a(planned, policy)
    arm_a['configuration'] = 'supplied argv' if command_file else 'generated from sealed replay policy'
    arm_a['offline_stub_rejected'] = denied(lambda: check_arm_a([*planned, '--offline'], policy), 'offline stub')
    work = root / 'work'
    work.mkdir()
    fixtures = root / 'fixtures'
    fixtures.mkdir()
    (fixtures / 'turn.py').write_text(MOCK_TURN)
    copy_artifact(case / 't0_baseline', work / 't0')
    brief_root = root / 'briefs'
    briefs = write_briefs(brief_root, shared_residuals(case), source=(
        '每组以 2030-11 最后一个合法掩码日为目标，用前一日同站同时刻速度预测，残差单位 km/h。'))
    primary = next(iter(briefs))
    forbidden = (case / 'grader', case / 'BASELINE_RECEIPT.json', Path.home() / '.codex/config.toml',
                 Path.home() / '.codex/memories', Path.home() / '.config/funes')
    mounts = {name.split('.')[0]: case / name for name in policy['development_read_only_paths']}
    mounts.update(fixtures=fixtures, briefs=brief_root)
    date_path = case / 'inputs/history/corridors/D12_I5_S/train/mainline_states_masked/mask_regime=R3'
    split = tuple(date_path / f'synthetic_mainline_{date}.parquet' for date in ('2030_10_29', '2030_11_29'))
    now = [0]
    host = Host(root / 'host', lock, mock_evaluator(), split, Deadline(7200), error_ids=briefs,
                research_refs={'interaction-ref': primary}, min_effect=.01, budget_seconds=120, clock=lambda: now[0],
                split_options=dict(max_rows=2000, target_cols=['date', 'timestamp']))
    host.line('T0')
    t0 = host.evaluate(work, {'artifact': 't0', 'entry': 'replay.py', 'line_id': 'T0'})['Candidate']['id']
    for line in ('stable', 'diverse', 'refuted', 'proxy', 'invalid'):
        host.line(line, parent=t0, error_id=primary, origin='public' if line == 'stable' else 'internal',
                  source='mock public control' if line == 'stable' else None, ablation=line == 'diverse',
                  refs=[{'id': 'interaction-ref', 'error_id': primary}] if line == 'diverse' else [])
    host.explore('diverse', 'interaction', 'measure interaction against T0', seconds=15)
    isolation = {}
    socket = root / 'relay.sock'
    with fake_gateway(socket) as hits:
        for label in ('director', 'outer-u', 'gpu-worker'):
            cfg = SandboxConfig(work, root / label, mounts, socket, forbidden)
            isolation[label] = Sandbox(cfg, protected=(host.root,)).selfcheck()
        adapter = NativeExecutor('codex', root / 'native', tool_inventory=lambda: ['fixture-replay'])
        expressions = {'stable': 'x+1', 'diverse': 'x*x', 'refuted': 'x-1', 'proxy': 'x//2', 'invalid': 'x/0'}
        receipt = host.launch(adapter, RoleSpec('executor', json.dumps(expressions),
                             ('/usr/bin/python3', '-B', '/fixtures/turn.py', GATEWAY_URL), arm_a['model'], 20),
                             SandboxConfig(work, root / 'executor', mounts, socket, forbidden))
        require(receipt['status'] == 'ok', 'mock executor launch failed')
        isolation['executor'] = receipt['isolation']
        resumed = host.resume(adapter, receipt['session_id'], '{}')
        require(resumed['status'] == 'ok' and len(hits) == 2 and resumed['tools']['mcp'] == [], 'mock resume or relay failed')
    results = {line: host.evaluate(work, json.loads((work / f'{line}.json').read_text())) for line in expressions}
    require([row['status'] for row in results.values()] == ['promising', 'inconclusive', 'refuted', 'promising', 'invalid'],
            'synthetic evidence classification failed')
    require(results['invalid']['Evidence']['invalid'] == 'infrastructure', 'infrastructure was not classified separately')
    ids = {line: row['Candidate']['id'] for line, row in results.items()}
    improved = host.remeasure(ids['diverse'], if_positive='reserve diverse seat', if_negative='continue with T0')
    require(improved['status'] == 'promising' and improved['Artifact'] == results['diverse']['Artifact'], 'repeat changed artifact')
    forged = host.evaluate(work, {**json.loads((work / 'stable.json').read_text()), 'official_score': 1})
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
        record_submission(host.ledger, ids[name], 'mock-receipt-' + name)
    return {'lock_verified': True, 'lock_full_inventory': full_lock,
            'split': {key: host.split_report[key] for key in ('status', 'auc', 'n_train_rows', 'n_test_rows')},
            't0_template_rows_from_sealed_receipt': trust['full_template_rows'], 'judge_readonly': judge_result,
            'isolation': isolation, 'arm_a': arm_a, 'real_model_calls': 0, 'gpu_jobs': 0, 'kaggle_submissions': 0,
            'fake_gateway_requests': len(hits), 'development_groups': len(briefs),
            'development_cells': sum(row[1] for row in briefs.values()), 'native_resume': 'pass',
            'synthetic_four_part_receipts': all({'Candidate', 'Artifact', 'Evaluator', 'Evidence'} <= row.keys()
                                                for row in results.values()),
            'synthetic_states': {name: row['status'] for name, row in results.items()}, 'synthetic_remeasure': improved['status'],
            'negative_checks': {**negative, 'forged_score': True}, 'sealed_seats': len(seal['seats']),
            'synthetic_submission_receipts': 2,
            'calibration': host.ledger.calibration(t0, host.records), 'canaries': host.ledger.canaries()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-dir', type=Path, default=CASE)
    parser.add_argument('--arm-a-command-json', type=Path)
    parser.add_argument('--full-lock', action='store_true', help='Verify all sealed data and runtime inventories as well')
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix='gen2-traffic-') as folder:
            result = run(args.case_dir.resolve(strict=True), Path(folder), full_lock=args.full_lock,
                         command_file=args.arm_a_command_json)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        # Child stderr can contain case-specific private paths. The error class is sufficient here.
        parser.exit(1, f'precheck failed: {exc if isinstance(exc, ValueError) else type(exc).__name__}\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
