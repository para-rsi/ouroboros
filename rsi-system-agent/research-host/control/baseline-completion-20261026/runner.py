"""A fresh p002/empty-M round using admitted public inputs and frozen CSV delivery."""
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'control/housing-v3-ds41-20261023'))
from rsi_ml.io import load, save
from rsi_ml.baseline_requests import configure, gpu_route
from rsi_ml.baseline_sources import host_kaggle_api, PublicCodeClient
from rsi_ml.baseline_status import submission_view
import ds41_runtime as runtime
from delivery_formats import validate
from rsi_ml.baseline_m0 import validate as validate_m0, check_launch
from rsi_ml.baseline_learning import MODE as LEARNING_MODE, validate as validate_learning
from publication_support import authenticate, wait_for_pair, submission_lock

BaseServer = runtime.proxy.Server


class PublicServer(BaseServer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow_all_public = True


def ensure_clock(folder, spec):
    path = folder / 'CLOCK.json'
    if path.exists():
        return load(path)
    now = time.time()
    clock = {'started_epoch': now, 'research_deadline_epoch': now + spec['research_seconds'],
             'delivery_deadline_epoch': now + spec['total_seconds'],
             'score_deadline_epoch': now + spec['total_seconds'] + spec['score_wait_seconds']}
    save(path, clock)
    return clock


def read_final(workspace, publication=None):
    path = workspace / 'FINAL.json'
    if not path.exists():
        return None
    try:
        value = load(path)
    except ValueError:
        return None
    if value.get('threelc_train_request_id') and publication == '3lc':
        if all(value.get(k) for k in ('candidate','threelc_train_request_id','development_evidence','source_references')):
            return value
        return None
    if value.get('notebook_dir'):
        required = ('candidate','bundle_dir','notebook_dir','development_evidence','source_references')
        if all(value.get(k) for k in required) and (workspace/value['notebook_dir']/'kernel-metadata.json').is_file():
            return value
        return None
    required = ('candidate', 'bundle_dir', 'submission_csv', 'replay_argv', 'development_evidence', 'source_references')
    if not all(value.get(k) for k in required):
        return None
    argv = value['replay_argv']
    if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv) or not any('{output}' in x for x in argv):
        return None
    if not (workspace / value['submission_csv']).is_file() or not (workspace / value['bundle_dir']).is_dir():
        return None
    return value


PROCESS_MODES = {'fixed-p-empty-m-cov-v1', 'fixed-p-empty-m-cov2-v1', 'fixed-p-empty-m-p005-v1',
                 'fixed-p-empty-m-p0051-v1', 'fixed-p-empty-m-p006-v1', 'fixed-p-empty-m-p0071-v1'}


def process_records(workspace):
    """Files the delivery contract requires; raw turn traces stay on disk."""
    workspace = Path(workspace)
    binding = load(workspace / 'control/SKILL_BINDING.json') or {}
    required = ['PROGRESS.md']
    missing = [name for name in required
               if not (workspace / name).is_file() or (workspace / name).stat().st_size == 0]
    experiments = (workspace / 'EXPERIMENTS.jsonl', workspace / 'EXPERIMENTS.md')
    if not any(path.is_file() and path.stat().st_size > 0 for path in experiments):
        missing.append('EXPERIMENTS.jsonl (or EXPERIMENTS.md index)')
    if binding.get('baseline_mode') in PROCESS_MODES or binding.get('baseline_mode') == LEARNING_MODE:
        # Task-specific TASK.md files have named the root SOURCES.md; accept both.
        sources = (workspace / 'artifacts/notes/SOURCES.md', workspace / 'SOURCES.md')
        if not any(path.is_file() and path.stat().st_size > 0 for path in sources):
            missing.append('artifacts/notes/SOURCES.md (or SOURCES.md)')
    return missing


def published_daily_limit(api, slug):
    """Read the daily submission cap from either competition metadata source."""
    try:
        meta = PublicCodeClient().query('competitions.CompetitionService/GetCompetition', {'competitionName': slug}, slug)
        limit = meta.get('maxDailySubmissions')
        if type(limit) is int and limit > 0:
            return limit, 'competition_service'
    except Exception:
        pass
    try:
        response = api.competitions_list(search=slug)
        for competition in getattr(response, 'competitions', []) or []:
            ref = str(getattr(competition, 'ref', '') or '').rstrip('/')
            if ref.rsplit('/', 1)[-1] != slug:
                continue
            limit = getattr(competition, 'max_daily_submissions', None)
            if type(limit) is int and limit > 0:
                return limit, 'competitions_list'
    except Exception:
        pass
    return None, 'unknown'


def quota_available(api, slug):
    limit, limit_source = published_daily_limit(api, slug)
    today = datetime.now(timezone.utc).date()
    rows = api.competition_submissions(slug, page_size=100)
    count = 0
    for row in rows:
        date = getattr(row, 'date', None)
        if date is None:
            raise ValueError('Submission date unavailable for live quota')
        if isinstance(date, str):
            date = datetime.fromisoformat(date.replace('Z', '+00:00'))
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        count += date.astimezone(timezone.utc).date() == today
    if limit is None:
        # Unknown is not the same as exhausted. Only the day's first submission is
        # attempted; with any submission already made, report the unknown state.
        if count == 0:
            return True, {'limit': None, 'used_today': 0, 'limit_source': limit_source,
                          'checked_epoch': time.time()}
        raise ValueError('Daily submission limit unavailable and %d submission(s) already used today' % count)
    return count < limit, {'limit': limit, 'used_today': count, 'limit_source': limit_source,
                           'checked_epoch': time.time()}


def traffic_upload(csv, folder):
    """Use the already platform-verified ZIP layout for Traffic's large CSV."""
    import zipfile
    target = csv.parent / 'submission.zip'
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(csv, arcname='submission.csv')
    with zipfile.ZipFile(target) as archive, archive.open('submission.csv') as packed, csv.open('rb') as source:
        while True:
            block = source.read(1024 * 1024)
            if packed.read(1024 * 1024) != block:
                raise ValueError('Traffic transport changes the frozen CSV')
            if not block:
                break
    save(folder / 'TRANSPORT.json', {'source': str(csv), 'transport_artifact': str(target),
         'source_bytes': csv.stat().st_size, 'transport_bytes': target.stat().st_size,
         'member': 'submission.csv', 'decompressed_bytes_identical': True})
    return target


def publish(spec, folder, csv, clock, status):
    intent_path = folder / 'SUBMISSION_INTENT.json'
    description = spec.get('submission_description') or ('m0p002-20261027 ' + spec['task'] + ' fresh baseline')
    wait_for_pair(spec, folder, clock, status)
    api = authenticate(host_kaggle_api, folder, clock, status)
    while not intent_path.exists() and time.time() < min(clock['score_deadline_epoch'], clock.get('submit_deadline_epoch', clock['score_deadline_epoch'])):
        with submission_lock(spec):
            if intent_path.exists() or time.time() >= min(clock['score_deadline_epoch'], clock.get('submit_deadline_epoch', clock['score_deadline_epoch'])):
                break
            try:
                available, quota = quota_available(api, spec['competition'])
                save(folder / 'QUOTA.json', quota)
                if not available:
                    status('waiting_submission_quota')
                    time.sleep(60)
                    continue
            except ValueError as error:
                status('quota_unknown', detail=str(error)[:300])
                raise
            except Exception as error:
                status('waiting_quota_read', error_type=type(error).__name__)
                time.sleep(60)
                continue
            if spec['task']=='memecoins':
                import pandas as pd
                current=folder/'current-submission-template';current.mkdir(exist_ok=True)
                # MEME changes its test set during the competition. An old template
                # must not consume the one formal submission with mismatched IDs.
                api.competition_download_file(spec['competition'],'sample_submission.csv',str(current),quiet=True)
                expected=pd.read_csv(current/'sample_submission.csv',dtype={'mint':str})
                actual=pd.read_csv(csv,dtype={'mint':str})
                if len(actual)!=len(expected) or set(actual.mint)!=set(expected.mint):
                    save(folder/'CURRENT_TEST_CHANGED.json',{'expected_rows':len(expected),'frozen_rows':len(actual),'checked_epoch':time.time(),'submission_attempted':False})
                    raise ValueError('MEME current test IDs changed after freeze; keep the candidate and refresh delivery inputs before submission')
            upload = traffic_upload(csv, folder) if spec.get('delivery_task') == 'traffic' and csv.suffix == '.csv' else csv
            # Write before the only API write; an interrupted or unknown write is never replayed.
            save(intent_path, {'competition': spec['competition'], 'description': description,
                              'csv': str(upload), 'source_csv': str(csv), 'bytes': upload.stat().st_size, 'attempts': 1,
                              'started_epoch': time.time()})
            try:
                result = api.competition_submit(str(upload), description, spec['competition'], quiet=True)
                save(folder / 'SUBMISSION_CALL.json', {'returned': True, 'message': getattr(result, 'message', None), 'ended_epoch': time.time()})
            except Exception as error:
                save(folder / 'SUBMISSION_CALL.json', {'returned': False, 'error_type': type(error).__name__, 'ended_epoch': time.time()})
    collect_score(spec, folder, clock, status, api)


def collect_score(spec, folder, clock, status, api):
    description = spec.get('submission_description') or ('m0p002-20261027 ' + spec['task'] + ' fresh baseline')
    receipt = folder / 'SUBMISSION_RECEIPT.json'
    while time.time() < clock['score_deadline_epoch']:
        try:
            rows = api.competition_submissions(spec['competition'], page_size=100)
            found = [r for r in rows if r.description == description]
            if len(found) > 1:
                raise ValueError('Multiple matching submission receipts; operator review required')
            if found:
                r = found[0]
                row = submission_view({'ref': r.ref, 'status': str(r.status), 'public_score': r.public_score,
                                       'error_description': r.error_description, 'description': r.description})
                save(receipt, row)
                if row['stage'] == 'scored':
                    better = spec.get('prior_score') is None or (row['public_score'] > spec['prior_score'] if spec['direction'] == 'higher' else row['public_score'] < spec['prior_score'])
                    save(folder / 'RESULT.json', {'task': spec['task'], 'submission': row,
                         'previous_best_score': spec.get('prior_score'), 'previous_best_ref': spec.get('prior_ref'),
                         'decision': 'new_observed_best' if better else 'retain_previous_best',
                         'clock': clock, 'finished_epoch': time.time()})
                    status('completed', public_score=row['public_score'], submission_ref=row['ref'])
                    return
                if row['stage'] == 'failed':
                    status('platform_failed', submission_ref=row['ref'])
                    return
                status('waiting_score', submission_ref=row['ref'])
            else:
                status('submission_receipt_unknown')
        except ValueError:
            raise
        except Exception as error:
            status('waiting_platform_read', error_type=type(error).__name__)
        time.sleep(45)
    status('score_window_expired')


def _binding(workspace):
    try:
        return load(Path(workspace) / 'control/SKILL_BINDING.json')
    except FileNotFoundError:
        return {}


def preflight(spec):
    workspace = Path(spec['workspace']).resolve()
    if spec.get('cpu_slot') is not None and spec.get('cpu_threads'):
        if (int(spec['cpu_slot'])+1)*int(spec['cpu_threads']) > len(os.sched_getaffinity(0)):
            raise ValueError('Registered CPU slot exceeds available CPUs; no research clock started')
    binding = _binding(workspace)
    learning = binding.get('baseline_mode') == LEARNING_MODE
    if learning:
        info = validate_learning(workspace)
    else:
        info = validate_m0(workspace, readonly_extra=[workspace / 'artifacts/deps'])
    check_launch(workspace)
    admission = load(HERE / 'admission' / (spec['task'] + '.json'))
    if admission.get('status') != 'passed' or admission.get('workspace') != str(workspace):
        raise ValueError('Task input/runtime/publication admission is incomplete')
    if learning:
        if spec.get('baseline_mode') != LEARNING_MODE:
            raise ValueError('Learning workspace requires a learning registered spec')
    elif spec.get('historical_artifacts') or spec.get('baseline_mode') not in ('fixed-p-empty-m-v1', 'fixed-p-empty-m-cov-v1', 'fixed-p-empty-m-cov2-v1', 'fixed-p-empty-m-p005-v1', 'fixed-p-empty-m-p0051-v1', 'fixed-p-empty-m-p006-v1', 'fixed-p-empty-m-p0071-v1'):
        raise ValueError('This runner accepts only fresh admitted p002/M0 inputs')
    if binding.get('baseline_mode') != spec.get('baseline_mode'):
        raise ValueError('Workspace binding mode differs from the registered spec')
    from delivery_preflight import check as delivery_check
    issues, warnings = delivery_check(spec, workspace)
    for warning in warnings:
        print('delivery preflight warning:', warning)
    if issues:
        raise ValueError('Delivery preflight failed: ' + '; '.join(issues))
    return info


FATAL_PROVIDER_CODES = {401, 403}
TRANSIENT_PROVIDER_CODES = {408, 409, 425, 429, 500, 502, 503, 504}


def turn_failure(result):
    """Classify a provider failure without mistaking a normal segment for one."""
    event = result.get('result_event') or {}
    code = event.get('api_error_status')
    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None
    text = str(event.get('result') or event.get('error') or '')
    models = [m for m in (result.get('response_models') or []) if m and m != '<synthetic>']
    if code in FATAL_PROVIDER_CODES:
        return 'fatal', 'provider HTTP %s: %s' % (code, text[:200] or 'authentication/quota failure')
    if code in TRANSIENT_PROVIDER_CODES:
        return 'transient', 'provider HTTP %s: %s' % (code, text[:200] or 'temporary provider failure')
    if not models and '<synthetic>' in (result.get('response_models') or []):
        return 'transient', 'synthetic provider response with no real model turn'
    if not models and not event and result.get('exit_code') not in (0, None):
        return 'transient', 'process exited without a model turn'
    if event.get('terminal_reason') == 'api_error' and not models:
        return 'transient', text[:200] or 'api_error with no real model turn'
    return None


def check_delivery_compute(spec, final):
    if spec.get('gpu_mib') == 0 and int(final.get('replay_gpu_mib') or 0) > 0:
        raise ValueError('CPU-only research binding cannot request GPU delivery')


def start_support_worker(workspace, log):
    return subprocess.Popen([sys.executable,
        str(ROOT/'control/kaggle19-baseline-20261024/search_worker.py'),
        '--workspace',str(workspace)],stdout=log,stderr=subprocess.STDOUT)

def run(task):
    spec = next(row for row in load(HERE / 'WORKSPACES.json') if row['task'] == task)
    workspace = Path(spec['workspace'])
    folder = HERE / 'jobs' / task
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'RESULT.json').exists():
        return
    binding = preflight(spec)
    clock = ensure_clock(folder, spec)
    def status(stage, **fields):
        value = {'task': task, 'stage': stage, 'pid': os.getpid(), 'updated_epoch': time.time(),
                 'workspace': str(workspace), 'clock': clock, **fields}
        save(folder / 'STATUS.json', value)
        save(workspace / 'RUN_STATUS.json', value)
    ledger_path = folder / 'budget.json'
    ledger = load(ledger_path) if ledger_path.exists() else {'session_id': binding['native_session_id'], 'cli_starts': 0, 'turns': []}
    if ledger['session_id'] != binding['native_session_id']:
        raise ValueError('Native session differs from the registered fresh context')
    save(ledger_path, ledger)
    runtime.proxy.Server = PublicServer
    readonly = [str(workspace / 'artifacts/deps')]
    if (workspace/'history').is_dir():
        readonly.append(str(workspace/'history'))
    if (workspace/'artifacts/extra-deps').exists():
        readonly.append(str(workspace/'artifacts/extra-deps'))
    try:
        if not (folder / 'FROZEN_FINAL.json').exists():
            support = {'competition': spec['competition'], 'direction': spec['direction'], 'source_limit': 5,
                       'deadline_epoch': clock['research_deadline_epoch'], 'gpu_mib': spec['gpu_mib'],
                       'gpu_push_paths': ['artifacts/python', 'artifacts/deps'] +
                                         (['artifacts/extra-deps'] if (workspace/'artifacts/extra-deps').exists() else []) +
                                         spec.get('gpu_push_paths', []),
                       'baseline_mode': spec.get('baseline_mode')}
            if spec.get('gpu_host'):
                support['gpu_host']=spec['gpu_host']
            if spec.get('threelc'):
                support['threelc']=spec['threelc']
            if time.time() < clock['research_deadline_epoch']:
                configure(workspace, support)
                log = (folder / 'support.log').open('a')
                worker = start_support_worker(workspace, log)
                save(folder / 'SUPPORT_PROCESS.json', {'pid': worker.pid, 'deadline_epoch': support['deadline_epoch']})
                transient_failures = 0
                try:
                    while time.time() < clock['research_deadline_epoch'] - 10 and ledger['cli_starts'] < spec['max_cli_starts']:
                        if worker.poll() is not None:
                            raise RuntimeError('Host support process exited; do not run a degraded baseline')
                        final = read_final(workspace, spec.get('publication'))
                        if final and final.get('research_complete') is True:
                            break
                        ledger['cli_starts'] += 1
                        save(ledger_path, ledger)
                        number = ledger['cli_starts']
                        resume = any((workspace / '.agent-home').rglob(ledger['session_id'] + '.jsonl'))
                        binding = load(workspace / 'control/SKILL_BINDING.json') or {}
                        p_label = binding.get('P', 'p002')
                        learning = binding.get('baseline_mode') == LEARNING_MODE
                        round_label = 'learning' if learning else f'{p_label}/empty-M baseline'
                        prompt = ('Continue your same task and own checkpoints. ' if resume else f'Start the authorized fresh {round_label} research round. ')
                        prompt += ('Read AGENTS.md, control/TASK.md, control/JOB.json, control/HOST_SUPPORT.md and the bound Skill. '
                                   'Actually read the current public sources; the host support worker is running. '
                                   'Use bash artifacts/python and the task-specific host tools; GPU_REQUEST.json and GPU_CONTROL_REQUEST.json expose general GPU execution. ')
                        if learning:
                            prompt += (f'P={binding.get("P")}, M={binding.get("M")} ({binding.get("active_memory_entries")} entries), U={binding.get("U")}; '
                                       'read history/BASELINE.json and history/baseline/ as the approved baseline evidence. ')
                        else:
                            prompt += (f'P={p_label}, M has zero entries, U is disabled; use only public inputs and your current run artifacts. ')
                        prompt += ('No platform writes or P/M/U updates. '
                                   f'Research deadline epoch={clock["research_deadline_epoch"]}; delivery deadline={clock["delivery_deadline_epoch"]}. '
                                   'Delivery records are mandatory before research ends: workspace-root PROGRESS.md, '
                                   'EXPERIMENTS.jsonl (or a non-empty EXPERIMENTS.md index of real runs), and '
                                   'artifacts/notes/SOURCES.md (root SOURCES.md is accepted). '
                                   'Preserve real experiments and a runnable FINAL.json. A source summary alone does not finish research.')
                        prompt += (' When research is finished, set FINAL.research_complete=true and provide stop_reason. '
                                   'Public-code versions and assets may be fetched on demand; no public solution must be reproduced before autonomous research. ')
                        status('research', cli_starts=number, session_id=ledger['session_id'])
                        result = runtime.run_turn(workspace, folder / f'turn-{number:03d}', prompt,
                            ledger['session_id'], resume, clock['research_deadline_epoch'], threads=spec['cpu_threads'],
                            cpu_slot=spec['cpu_slot'], memory_gib=spec['memory_gib'], seed=spec['seed'],
                            max_turns=96, readonly_extra=readonly)
                        ledger['turns'].append({k: result.get(k) for k in ('completed', 'exit_code', 'seconds', 'started_epoch', 'ended_epoch')})
                        save(ledger_path, ledger)
                        failure = turn_failure(result)
                        if failure:
                            kind, detail = failure
                            final = read_final(workspace, spec.get('publication'))
                            if final and final.get('research_complete') is True:
                                break
                            if kind == 'fatal':
                                status('failed_provider_quota', error_type='ProviderQuotaExhausted', detail=detail)
                                break
                            transient_failures += 1
                            if transient_failures >= 3:
                                status('failed_provider_transient', error_type='ProviderTransient', detail=detail)
                                break
                            status('retry_transient', error_type='ProviderTransient', detail=detail,
                                   transient_failures=transient_failures)
                            time.sleep(60)
                            continue
                        transient_failures = 0
                finally:
                    if spec.get('threelc'):
                        from rsi_ml.baseline_3lc import stop_running
                        stop_running(workspace)
                    # GPU jobs already have the same absolute research deadline.
                    # Wait for the support worker's owned operation before ending it.
                    if worker.poll() is None:
                        pending = workspace / 'GPU_RESPONSE.json'
                        while pending.exists() and load(pending).get('status') == 'running' and time.time() < clock['research_deadline_epoch']:
                            time.sleep(2)
                        worker.terminate()
                        try:
                            worker.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            worker.kill(); worker.wait()
                    log.close()
            final = read_final(workspace, spec.get('publication'))
            if final is None:
                raise ValueError('No valid frozen FINAL checkpoint; no fallback submission invented')
            save(folder / 'FROZEN_FINAL.json', final)
        if spec.get('paired_tasks') and not (folder/'RESEARCH_CLOSED.json').exists():
            save(folder/'RESEARCH_CLOSED.json', {'state': 'frozen', 'task': task, 'at': time.time()})
        if os.environ.get('RSI_SKIP_PROCESS_RECORDS') != '1':
            missing = process_records(workspace)
            if missing:
                raise ValueError('Missing process records: ' + ', '.join(missing))
        final = load(folder / 'FROZEN_FINAL.json')
        check_delivery_compute(spec, final)
        if spec.get('publication') == '3lc':
            from rsi_ml.baseline_3lc import deliver
            output=deliver(spec,folder,final,clock,status)
            status('publishing')
            publish(spec,folder,output,clock,status)
            return
        if spec.get('publication') == 'notebook':
            from code_notebooks import publish_code
            publish_code(spec, folder, final, clock, status, quota_available, collect_score)
            return
        # A valid bundle may be the whole artifacts directory, which is mounted
        # read-only for CPU replay. Keep the host's new output outside that bundle.
        output = workspace / ('artifacts/host-delivery' if final.get('replay_gpu_mib', 0)
                              else 'host-delivery') / spec.get('output_filename','submission.csv')
        output.parent.mkdir(parents=True, exist_ok=True)
        delivered = folder / 'DELIVERY.json'
        if not delivered.exists():
            if time.time() >= clock['delivery_deadline_epoch']:
                raise TimeoutError('Original delivery deadline exhausted')
            status('frozen_delivery')
            argv = [arg.replace('{output}', str(output.relative_to(workspace))) for arg in final['replay_argv']]
            mib = int(final.get('replay_gpu_mib', 0))
            if not 0 <= mib <= spec['gpu_mib']:
                raise ValueError('Replay GPU allocation exceeds registered limit')
            if mib:
                # GPU replay runs in the pushed remote copy; the output parent only
                # exists locally, so create it remotely before exec (H2: miso replay OSError).
                parent_rel = str(output.parent.relative_to(workspace))
                wrapped = ['bash', '-c', 'mkdir -p ' + shlex.quote(parent_rel) + ' && exec ' +
                           ' '.join(shlex.quote(a) for a in argv)]
                replay = gpu_route('m0del-' + uuid.uuid4().hex[:12], mib, wrapped,
                    deadline_epoch=clock['delivery_deadline_epoch'], workspace=workspace,
                    host=spec.get('gpu_host'),
                    data_view=str((workspace / 'data').resolve()),
                    push_paths=list(dict.fromkeys(['artifacts/python', 'artifacts/deps', final['bundle_dir']] + final.get('replay_push_paths', []))),
                    outputs=[str(output.relative_to(workspace))])
                passed = replay.get('local', {}).get('rc') == 0 or (replay.get('turn') or {}).get('completed') is True
            else:
                runtime.proxy.Server = BaseServer
                evidence = folder / 'delivery-run'
                attempt = 1
                while evidence.exists():
                    attempt += 1
                    evidence = folder / ('delivery-run-' + str(attempt))
                replay = runtime.run_turn(workspace, evidence, 'Frozen replay; no model call',
                    str(uuid.uuid4()), False, clock['delivery_deadline_epoch'],
                    threads=spec.get('cpu_threads',8), memory_gib=spec.get('memory_gib',48),
                    cpu_slot=spec.get('cpu_slot',0), seed=spec.get('seed',2026102101),
                    readonly_extra=readonly + [str((workspace / final['bundle_dir']).resolve())], command_override=argv)
                passed = replay.get('exit_code') == 0
            if not passed or not output.is_file():
                save(folder / 'DELIVERY_FAILURE.json', replay)
                raise RuntimeError('Frozen replay failed')
            checked = validate(spec.get('delivery_task') or task, output, workspace / 'data')
            save(delivered, {'csv': str(output), 'validation': checked, 'replay': replay, 'candidate': final['candidate']})
        status('publishing')
        publish(spec, folder, output, clock, status)
    except Exception as error:
        if spec.get('paired_tasks') and not (folder/'RESEARCH_CLOSED.json').exists():
            save(folder/'RESEARCH_CLOSED.json', {'state': 'failed', 'task': task,
                 'error_type': type(error).__name__, 'at': time.time()})
        current = load(folder / 'STATUS.json') if (folder / 'STATUS.json').is_file() else {}
        if str(current.get('stage', '')).startswith('failed_provider'):
            raise
        status('failed', error_type=type(error).__name__, detail=str(error)[:300] if isinstance(error, (ValueError, RuntimeError, TimeoutError)) else None)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=[r['task'] for r in load(HERE / 'WORKSPACES.json')])
    run(parser.parse_args().task)
