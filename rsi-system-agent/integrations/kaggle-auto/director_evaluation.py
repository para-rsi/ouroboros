"""Executor returns, Host evaluation, and candidate recording."""

import copy
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

from rsi_agent.bridge import process_identity, read_json, write_json
from rsi_agent.director_artifacts import _file_sha256_prefix, freeze_candidate
from rsi_agent.director_native import terminate_host_tree
from rsi_agent.director_outcomes import TERMINAL, failure, outcome_tags
from rsi_agent.plugins.transport_recovery import (
    classify_interruption as native_recovery_reason,
    defer_transport_retry,
    native_retry_session,
    native_session,
    transport_retry_only,
)

RETURN_FIELDS = {'schema_version', 'task_id', 'status', 'conclusion', 'reason',
                 'evidence_level', 'evaluation', 'negative_findings', 'artifacts', 'raw_records', 'candidate'}


def collect_return(controller, tid, entry, reason=None):
    path = Path(entry['output'])
    checkpoint = Path(entry['workspace'])/'CANDIDATE_CHECKPOINT.json'
    checkpoint_owned = False
    checkpoint_mtime_ns = None
    if checkpoint.is_file():
        try:
            checkpoint_mtime_ns = checkpoint.stat().st_mtime_ns
            ckpt_doc = read_json(checkpoint)
            checkpoint_owned = isinstance(ckpt_doc, dict) and ckpt_doc.get('task_id') == tid
        except (OSError, ValueError, TypeError):
            checkpoint_owned = False
            checkpoint_mtime_ns = None
    prev_ckpt_mtime_ns = entry.get('_seen_checkpoint_mtime_ns')
    checkpoint_fresh = checkpoint_mtime_ns is not None and (
        prev_ckpt_mtime_ns is None or checkpoint_mtime_ns != prev_ckpt_mtime_ns
    )
    alive = controller.state['status']=='running' and time.time()<controller.config['budget']['deadline_epoch']
    can_recover = bool(controller.config.get('evaluation')) and checkpoint_owned and checkpoint_fresh and alive
    interruption = native_recovery_reason(entry['evidence'])
    recovered = False
    recovered_source = checkpoint
    output_length_return_recovered = False
    exit_record = {}
    try:
        exit_path = Path(entry['evidence'])/'EXIT.json'
        exit_record = read_json(exit_path) if exit_path.exists() else {}
        controller._record_subscription_usage(tid, entry['evidence'])
        script_return = None
        if (exit_record.get('exit_code') != 0 and reason is None and interruption == 'output_length'
                and alive and path.is_file()):
            try:
                doc = read_json(path)
                if isinstance(doc, dict) and RETURN_FIELDS <= doc.keys() and doc.get('task_id') == tid:
                    script_return = doc
            except (OSError, ValueError, TypeError):
                script_return = None
        if script_return is not None and script_return.get('candidate') is None:
            output_length_return_recovered = True
        elif script_return is not None and script_return.get('candidate') and bool(controller.config.get('evaluation')) and not can_recover:
            recovered = True
            recovered_source = path
        elif can_recover and (reason is not None or exit_record.get('exit_code') != 0):
            path = checkpoint; recovered = True; recovered_source = checkpoint
        elif exit_record.get('exit_code') != 0:
            raise ValueError('Native execution failed; preserve any partial artifact')
        try:
            result = read_json(path)
            if not isinstance(result,dict) or not RETURN_FIELDS <= result.keys():
                raise ValueError('Incomplete RETURN contract')
        except (OSError,ValueError,TypeError):
            if not can_recover or recovered:
                raise
            path = checkpoint; result = read_json(path); recovered = True; recovered_source = checkpoint
        archive = Path(entry['evidence']) / 'RETURN.raw.json'
        if not archive.exists():
            original = Path(entry['output'])
            shutil.copyfile(original if original.is_file() else path, archive)
        if recovered and recovered_source == checkpoint:
            shutil.copyfile(checkpoint, Path(entry['evidence'])/'CANDIDATE_CHECKPOINT.raw.json')
        if not RETURN_FIELDS <= result.keys() or result['schema_version'] != 1:
            raise ValueError('Incomplete RETURN contract')
        if result['task_id'] != tid or result['status'] not in TERMINAL - {'stopped'}:
            raise ValueError('Return identity/status differs')
        if not {'config', 'results'} <= result['evaluation'].keys():
            raise ValueError('Return needs explicit evaluation configuration and result')
        if any(not isinstance(result[k], list) for k in ('negative_findings', 'artifacts', 'raw_records')):
            raise ValueError('Return evidence references must be arrays')
        candidate = result['candidate']
        if candidate:
            if result['status'] == 'completed' and not controller.config.get('evaluation') and any(not isinstance(result['evaluation'][k], dict) or
                    not result['evaluation'][k] for k in ('config', 'results')):
                raise ValueError('Completed candidate has no recorded evaluation configuration/results')
            workspace_dir = Path(entry['workspace']).resolve()
            value = Path(candidate['path'])
            value = value if value.is_absolute() else workspace_dir / value
            value = value.resolve()
            owned_frozen = next((r for r in reversed(controller.state.get('candidates', []))
                if r.get('task_id') == tid and isinstance((r.get('return') or {}).get('candidate'), dict)
                and Path(r['return']['candidate']['path']).resolve() == value), None)
            if (not value.is_relative_to(workspace_dir) and owned_frozen is None) or not value.is_file():
                raise ValueError('Candidate is not an artifact in the owned workspace')
            candidate['path'] = str(value)
            if candidate.get('delivery_path'):
                delivery = Path(candidate['delivery_path'])
                delivery = (delivery if delivery.is_absolute() else workspace_dir / delivery).resolve()
                frozen_delivery = (Path(owned_frozen['return']['candidate']['delivery_path']).resolve()
                    if owned_frozen and owned_frozen['return']['candidate'].get('delivery_path') else None)
                if not delivery.is_relative_to(workspace_dir) and delivery != frozen_delivery:
                    result['delivery_input_error']='Delivery path is outside the owned workspace'
                    candidate.pop('delivery_path')
                elif delivery.exists() and not (delivery.is_file() or delivery.is_dir()):
                    result['delivery_input_error']='Delivery must be a file or directory'
                    candidate.pop('delivery_path')
                else:
                    # Format/missing-content failures belong to the separate
                    # Host qualification, not to development-return parsing.
                    candidate['delivery_path'] = str(delivery)
        if result.get('action', 'finish') not in ('checkpoint', 'finish'):
            raise ValueError('Return action must be checkpoint or finish')
        if output_length_return_recovered:
            result['output_length_return_recovery'] = {
                'source': str(path), 'native_exit_code': exit_record.get('exit_code')}
        if recovered:
            if result['status']!='completed' or not candidate:
                raise ValueError('Saved checkpoint must name an existing candidate awaiting Host validation')
            result.update(action='checkpoint', checkpoint_recovery={
                'source':str(recovered_source),'native_exit_code':exit_record.get('exit_code'),
                'host_stop_reason':reason,'scope':'Explicit saved files; not a successful native exit or a qualified delivery'})
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        recovered = False
        result = failure(tid, reason or f'Execution/return failure ({type(error).__name__}): {error}; raw output is preserved',
                         'budget_exhausted' if reason == 'allocation_deadline' else 'failed')
    # Recovery is a Host observation, including when a researcher reused an old RETURN.
    result.pop('native_interruption', None)
    if reason and not recovered:
        result = {**result, 'status': 'budget_exhausted' if reason in ('allocation_deadline', 'model_allocation_exhausted', 'original_deadline', 'research_window_closed') else 'failed', 'reason': reason}
    result['native_exit_code'] = exit_record.get('exit_code')
    if reason:
        result['host_stop_reason'] = reason
    denial=controller.budget.denied_reasons.get(tid)
    if denial:
        result['budget_denial']={'owner':tid,'reason':denial,
            'owner_api_usd_limit':entry['task']['budget'].get('api_usd_limit'),
            'group_api_dollars':controller.budget.api_dollars()}
        result['reason']+='; Host admission: '+denial
    result['backend'] = controller.config['backend']
    result['native_records'] = entry['evidence']
    if reason is None and result['status'] == 'failed' and not denial:
        if interruption == 'subscription_quota':
            has_fallback = controller._handle_subscription_quota('executor', entry)
            if has_fallback:
                result['reason'] = ('Codex subscription quota reached; switching to fallback_model via gateway; '
                                    'original error and partial artifacts remain in ' + entry['evidence'])
                result['native_interruption'] = 'subscription_quota'
            else:
                result['reason'] = ('Codex subscription quota reached with no fallback_model configured; '
                                    'original error and partial artifacts remain in ' + entry['evidence'])
        elif interruption:
            result['reason'] = ('Native ' + interruption + ' interrupted before a completed RETURN; '
                                'original error and partial artifacts remain in ' + entry['evidence'])
            if native_retry_session(entry, interruption):
                result['native_interruption'] = interruption
        elif exit_record.get('failure') == 'CLAUDE_MAX_TURNS':
            result['reason'] = 'Claude reached the configured invocation turn limit; raw output is preserved'
    if checkpoint_mtime_ns is not None:
        entry['_seen_checkpoint_mtime_ns'] = checkpoint_mtime_ns
    if result['status'] in ('completed', 'refuted') and result.get('candidate') and controller.config.get('evaluation'):
        controller.start_evaluation(tid, entry, result)
        return
    controller.finish_return(tid, entry, result)


def start_evaluation(controller, tid, entry, result):
    folder = controller.root / 'evaluations' / (tid + '-' + str(entry.get('native_invocations', 0)))
    folder.mkdir(parents=True, exist_ok=True)
    settings = copy.deepcopy(controller.config['evaluation'])
    settings.setdefault('known_results', [])
    for record in controller.state['candidates']:
        prior = record['return'].get('host_evaluation')
        if prior:
            receipt = read_json(prior)
            settings['known_results'].append({'candidate': receipt['candidate'], 'receipt': prior})
    whole_deadline = controller.config['budget']['deadline_epoch']
    if controller.config['condition'] in ('S', 'I'):
        eval_deadline = whole_deadline
    else:
        reserve_seconds = max(0, controller.config.get('closeout', {}).get('seconds', 0))
        eval_deadline = min(whole_deadline, max(entry['deadline_epoch'], whole_deadline - reserve_seconds // 2))
    request = {'candidate': result['candidate']['path'], 'evaluation': settings,
        'workspace': entry['workspace'], 'evidence': str(folder),
        'deadline_epoch': eval_deadline}
    if controller.config.get('delivery_validation'):
        delivery_settings=copy.deepcopy(controller.config['delivery_validation'])
        delivery_settings.setdefault('known_results',[])
        for record in controller.state['candidates']:
            prior = record['return'].get('delivery_validation') or {}
            if prior.get('valid') and prior.get('candidate') and prior.get('receipt'):
                delivery_settings['known_results'].append({'candidate': prior['candidate'], 'receipt': prior['receipt']})
        deliv_cand = result['candidate'].get('delivery_path')
        if (isinstance(deliv_cand, str) and deliv_cand
                and controller._is_competition() and not controller._is_kernels_only_competition()):
            dp = Path(deliv_cand)
            if dp.is_dir() and not (dp / 'kernel-metadata.json').is_file():
                expected_sub = str((controller.config.get('mid_submissions') or {}).get('submission_filename') or 'submission.csv')
                if (dp / expected_sub).is_file():
                    deliv_cand = str((dp / expected_sub).resolve())
                elif (dp / 'submission.csv').is_file():
                    deliv_cand = str((dp / 'submission.csv').resolve())
                else:
                    csvs = sorted(p for p in dp.iterdir() if p.is_file() and p.suffix.lower() == '.csv')
                    if len(csvs) == 1:
                        deliv_cand = str(csvs[0].resolve())
        request.update(delivery_candidate=deliv_cand,
                       delivery_validation=delivery_settings,
                       delivery_input_error=result.get('delivery_input_error'))
        if controller._allow_readonly_symlinks():
            request['allow_readonly_symlinks'] = True
        if controller._forbidden_symlink_roots():
            request['forbidden_symlink_roots'] = controller._forbidden_symlink_roots()
    write_json(folder / 'REQUEST.json', request)
    source = Path(controller.config['native']['host_source'])
    python = controller.config['native'].get('host_python', sys.executable)
    command = [python, '-B', str(source / 'rsi-host'), 'evaluate-candidate', '--request', str(folder / 'REQUEST.json')]
    with (folder / 'helper.log').open('a') as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
    key = tid + ':evaluation'
    controller.processes[key] = process
    entry.update(status='evaluating', pending_return=result,
        evaluation={'pid': process.pid, 'process_identity': process_identity(process.pid),
            'backend': 'native', 'host_source': str(source), 'folder': str(folder),
            'owner': key, 'deadline_epoch': eval_deadline})
    controller.save()


def collect_evaluation(controller, tid, entry):
    operation = entry['evaluation']
    result = entry.pop('pending_return')
    try:
        receipt_path = Path(operation['folder']) / 'RECEIPT.json'
        receipt = read_json(receipt_path)
        if receipt.get('valid') is not True:
            raise ValueError('Host rejected the candidate')
        result['researcher_evaluation'] = result['evaluation']
        result['evaluation'] = {'config': {'metric': receipt['metric'], 'mode': receipt['mode'],
            'protocol': receipt['protocol'], 'receipt': str(receipt_path)},
            'results': {**receipt['results'], receipt['metric']: receipt['value']}}
        result['candidate'] = {**result['candidate'], 'original_path': result['candidate']['path'],
                               'path': receipt['candidate']}
        result['host_evaluation'] = str(receipt_path)
        if controller.config.get('delivery_validation'):
            result['delivery_validation']=receipt.get('delivery',{'valid':False,'reason':'No Host delivery qualification'})
            result['candidate'].pop('delivery_path',None)
            if result['delivery_validation'].get('valid'):
                result['candidate']['delivery_path']=result['delivery_validation']['candidate']
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = failure(tid, 'Host candidate evaluation failed: ' + str(error))
        scorer_result = Path(operation['folder'])/'SCORER_RESULT.json'
        if scorer_result.exists():
            result['host_feedback'] = read_json(scorer_result)
        error_path = Path(operation['folder']) / 'ERROR.json'
        if error_path.exists():
            result['reason'] = 'Host candidate evaluation failed: ' + read_json(error_path)['reason']
        result['host_evaluation_error'] = str(error_path)
    controller.finish_return(tid, entry, result)


def _update_best_tracker(controller, result):
    val, mode = controller._primary_score(result)
    if val is None:
        return False
    sign = 1.0 if mode == 'max' else -1.0
    prev = controller.state.get('best_tracked_score')
    if prev is None or sign * (val - prev) > 1e-12:
        controller.state['best_tracked_score'] = val
        controller.state['last_best_epoch'] = time.time()
        return True
    return False


def _should_defer_director_wake(controller, tid, entry, result, requeue, improved):
    if controller.config['condition'] != 'D' or controller.state['phase'] != 'research':
        return False
    if (requeue and not improved and int(entry.get('consecutive_noop_streak') or 0) >= 1
            and result.get('status') == 'completed' and result.get('action') == 'checkpoint'
            and not result.get('host_evaluation_error') and not result.get('native_interruption')):
        director = controller.state.get('director')
        if director and director.get('status') in ('running', 'pending'):
            return True
    coalesce_s = float(controller.config.get(
        'director_checkpoint_coalesce_seconds',
        1500 if controller.config['backend'] == 'native' else 0,
    ) or 0)
    if coalesce_s <= 0:
        return False
    if not (requeue and result.get('status') == 'completed' and result.get('action') == 'checkpoint'):
        return False
    if result.get('host_evaluation_error') or result.get('native_interruption'):
        return False
    occupied = sum(e['status'] in ('pending', 'running', 'evaluating') for e in controller.state['tasks'].values())
    if occupied < controller.config['max_executors']:
        return False
    if improved and controller._mid_enabled():
        return False
    last_dir = controller.state.get('last_director_completed_epoch') or controller.config['started_epoch']
    return (time.time() - last_dir) < coalesce_s


def _check_early_stop(controller):
    early = controller.config.get('early_stop')
    if (not isinstance(early, dict) or not early.get('enabled')
            or controller.config['condition'] != 'D' or controller.state['phase'] != 'research'):
        return False
    tasks = list(controller.state['tasks'].values())
    if any(e['status'] == 'evaluating' for e in tasks):
        return False
    candidates = controller.state.get('candidates', [])
    if not candidates:
        return False
    now = time.time()
    min_gpu = early.get('on_gpu_exhausted_min_seconds')
    if min_gpu is not None and controller.config['budget'].get('gpu_seconds', 0) > 0:
        gpu_ctx = controller.budget_context().get('gpu_job_wall') or {}
        rem = float(gpu_ctx.get('group_remaining_seconds', 0))
        resv = float(gpu_ctx.get('reserved_seconds', 0))
        if resv <= 0 and rem < float(min_gpu):
            controller.event('early_stop.triggered', {'reason': 'gpu_budget_exhausted', 'gpu_remaining_seconds': rem, 'threshold': float(min_gpu)})
            controller.enter_closeout()
            return True
    plateau_s = early.get('plateau_seconds')
    if plateau_s is not None and float(plateau_s) > 0:
        anchor = max(float(controller.config['started_epoch']), float(controller.state.get('last_best_epoch') or controller.config['started_epoch']))
        if (now - anchor) >= float(plateau_s):
            controller.event('early_stop.triggered', {'reason': 'score_plateau', 'since_last_best_seconds': round(now - anchor, 1), 'threshold': float(plateau_s)})
            controller.enter_closeout()
            return True
    return False


def finish_return(controller, tid, entry, result):
    followup_id=entry.get('plan_followup_candidate_id')
    context=Path(entry.get('evidence') or controller.root/'native'/tid)/'RESOURCE_CONTEXT.json'
    if context.is_file():
        facts=read_json(context)
        result['host_resource_facts']={'snapshot':str(context),
            'index':str(context.with_suffix('.md')),'checked_epoch':facts['checked_epoch'],
            'observation_scope':'native_turn_start; refresh in the next native turn',
            'task_limits':facts['status']['task_limits'],
            'gpu_job_wall_remaining_seconds':facts['status']['gpu_job_wall_remaining_seconds'],
            'assets':[{'id':a['id'],'complete_on_disk':a.get('complete_on_disk'),
                       'execution_access':a.get('execution_access',{})} for a in facts['assets']]}
    continuation = (result.get('action') == 'checkpoint' or result.get('host_evaluation_error') or result.get('native_interruption') or
        (controller.config['condition'] in ('S','I') and controller.config.get('research_stop_policy') == 'fixed-deadline'))
    if result.get('status') in ('completed', 'refuted') and result.get('candidate'):
        if controller.config.get('delivery_validation') and result['candidate'].get('delivery_path'):
            result['candidate']=freeze_candidate(result['candidate'],controller.root/'candidates'/
                (tid+'-'+str(entry.get('native_invocations',0))),run_root=controller.root)
        elif continuation and not result.get('host_evaluation'):
            original = Path(result['candidate']['path'])
            saved = controller.root / 'candidates' / (tid + '-' + str(entry.get('native_invocations', 0))) / original.name
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, saved)
            saved.chmod(0o400)
            result['candidate'] = {**result['candidate'], 'path': str(saved), 'original_path': str(original)}
        candidate_id=tid+':'+str(entry.get('native_invocations',0))
        candidate_record = {'id':candidate_id,'task_id':tid,'return':copy.deepcopy(result),
            'candidate_sha256':_file_sha256_prefix((result.get('candidate') or {}).get('path')),
            'next_plan':result.get('next_plan'),
            'plan_status':'recorded' if result.get('next_plan') else 'not_recorded',
            'code_parent_candidate_id':entry.get('inherited_candidate_id'),
            'followups':[]}
        controller.plugins.dispatch_hook('on_record_candidate', controller, tid, entry, result, candidate_record)
        controller.state['candidates'].append(candidate_record)
        entry['plan_followup_candidate_id']=candidate_id
    controller.plugins.dispatch_hook('on_finish_return', controller, tid, entry, result)
    if result.get('env_facts'):
        controller._append_orientation_env_facts(tid, result.get('env_facts'))
    write_json(controller.root / 'tasks' / tid / 'RETURN.json', result)
    entry.update(status=result['status'], returned_epoch=time.time(), **{'return': result})
    recovery_enabled = controller.plugins.has('transport_recovery')
    noop_limit = int(controller.config.get('max_noop_checkpoint_requeues', 2) or 0)
    noop_streak = int(entry.get('consecutive_noop_streak') or 0)
    if not controller.plugins.has('diagnostics') and result.get('candidate'):
        shas = [r.get('candidate_sha256') for r in controller.state.get('candidates', []) if r.get('task_id') == tid]
        cur_sha = shas[-1] if shas else None
        noop_streak = 0
        if cur_sha:
            for prev_sha in reversed(shas[:-1]):
                if prev_sha == cur_sha:
                    noop_streak += 1
                else:
                    break
        entry['consecutive_noop_streak'] = noop_streak
    noop_capped = (
        noop_limit > 0 and result.get('action') == 'checkpoint' and result.get('status') == 'completed'
        and not result.get('host_evaluation_error') and not result.get('native_interruption')
        and noop_streak >= noop_limit
    )
    delivery_done = (
        bool(entry.get('delivery_only')) and result.get('status') in ('completed', 'refuted')
        and not result.get('host_evaluation_error') and not result.get('native_interruption')
    )
    requeue = ((result['status'] == 'completed' or result.get('host_evaluation_error') or (recovery_enabled and result.get('native_interruption'))) and continuation and
            not noop_capped and not delivery_done and
            controller.state['status'] == 'running' and not entry.get('stop_requested') and
            (controller.state['phase'] == 'research' or (entry.get('delivery_only') and recovery_enabled and result.get('native_interruption'))) and time.time() < entry['deadline_epoch'] and
            tid not in controller.budget.denied_owners and not controller.budget.exhausted())
    actual_session = native_session(entry['evidence']) if requeue else None
    if requeue and result.get('native_interruption') == 'provider_transport':
        requeue = bool(actual_session) and defer_transport_retry(entry)
    elif requeue and result.get('native_interruption') == 'subscription_quota':
        entry['transport_retry_at'] = min(entry['deadline_epoch'], time.time() + 5)
        requeue = entry['transport_retry_at'] < entry['deadline_epoch']
    if requeue:
        if result.get('native_interruption') == 'subscription_quota':
            entry['session'] = str(uuid.uuid4())
            entry['resume'] = False
        elif actual_session:
            entry['session'] = actual_session
            entry['resume'] = True
        elif controller.config['backend'] == 'native' and not entry.get('resume'):
            entry['session'] = str(uuid.uuid4())
            entry['resume'] = False
        output = Path(entry['output'])
        if output.exists():
            archive = Path(entry['evidence']) / 'RETURN.raw.json'
            if not archive.exists():
                shutil.copyfile(output, archive)
            output.unlink()
        entry.update(status='pending', resume_pending=True)
    else:
        entry.pop('resume_pending', None)
    if noop_capped:
        controller.event('task.noop_requeue_stopped', {'task_id': tid, 'consecutive_noop': noop_streak, 'limit': noop_limit})
    retry_only = transport_retry_only(result, bool(requeue))
    if not retry_only:
        entry.pop('transport_retry_delay', None)
        entry.pop('transport_retry_at', None)
    feedback_changed = not (retry_only and controller.config['condition'] == 'D' and controller.state['phase'] == 'research')
    if followup_id and feedback_changed:
        previous=next((r for r in controller.state['candidates'] if r.get('id')==followup_id),None)
        if previous:
            observed={'candidate_id':followup_id,'task_id':tid,'native_invocation':entry.get('native_invocations',0),
                'planned_next':previous.get('next_plan'),'researcher_reported_outcome':result.get('plan_outcome'),
                'actual_return_status':result['status'],'reason':result.get('reason'),
                'host_evaluation':result.get('host_evaluation'),'raw_records':result.get('raw_records',[]),
                'native_records':entry.get('evidence'),
                'measured_progress':controller.research_progress(tid if controller.config['condition'] in ('S','I') else None)}
            previous.setdefault('followups',[]).append(observed)
            controller.event('candidate.followup',observed)
    if entry['status'] in TERMINAL:
        if entry['status'] in ('budget_exhausted', 'stopped') and not result.get('candidate'):
            p_files = controller._scan_partial_workspace_files(entry.get('workspace'), limit=8)
            if p_files:
                entry['partial_files'] = p_files
        cleanup=controller.close_gpu_jobs('GPU_LINE-'+tid+'-'+str(entry.get('native_invocations',0))+'.json',
                                    workspaces=[entry['workspace']])
        if cleanup is not None:
            entry['gpu_cleanup']=cleanup
            result['resource_cleanup']=cleanup
            write_json(controller.root/'tasks'/tid/'RETURN.json',result)
    tags=outcome_tags(result,controller_reason=controller.state.get('reason'),
                      delivery_required=bool(controller.config.get('delivery_validation')))
    result.update(tags)
    for record in controller.state.get('candidates',[]):
        if record['task_id']==tid and record.get('id')==tid+':'+str(entry.get('native_invocations',0)):
            record['return'].update(tags)
    improved = False
    if result.get('status') in ('completed', 'refuted') and result.get('candidate'):
        improved = _update_best_tracker(controller, result)
        if hasattr(controller, 'sync_best_saved_selection'):
            controller.sync_best_saved_selection()
    if result.get('status') == 'blocked' and hasattr(controller, 'record_blocked_help_request'):
        controller.record_blocked_help_request(tid, entry, result)
    controller.refresh_shared_board()
    write_json(controller.root/'tasks'/tid/'RETURN.json',result)
    deferred = False
    if feedback_changed:
        if _should_defer_director_wake(controller, tid, entry, result, bool(requeue), improved):
            deferred = True
            controller.state['deferred_director_wake'] = True
            controller.event('director.wake_deferred', {
                'task_id': tid,
                'occupied': sum(e['status'] in ('pending', 'running', 'evaluating') for e in controller.state['tasks'].values()),
                'max_executors': controller.config['max_executors'],
            })
        else:
            controller.state['revision'] += 1
            controller.state['deferred_director_wake'] = False
    controller.save()
    controller.event('return', {'task_id': tid, 'return': result, 'feedback_changed': feedback_changed,
                          'deferred_director_wake': deferred,
                          'transport_retry_at': entry.get('transport_retry_at')})


def evaluate_final_once(controller):
    settings=controller.config.get('final_evaluation')
    if not settings or controller.state['status']!='completed' or not controller.state.get('selection'):return
    folder=Path(settings['evidence']);folder.mkdir(parents=True,exist_ok=True)
    request={'candidate':controller.state['selection']['path'],'workspace':str(controller.root),
        'evidence':str(folder),'scope':'final','evaluation':settings['evaluation'],
        'deadline_epoch':controller.config['budget']['deadline_epoch']}
    write_json(folder/'REQUEST.json',request)
    native=controller.config['native'];source=Path(native['host_source'])
    command=[native.get('host_python',sys.executable),'-B',str(source/'rsi-host'),
             'evaluate-candidate','--request',str(folder/'REQUEST.json')]
    outcome={'scope':'final','feedback_to_researcher':False}
    try:
        remaining=controller.config['budget']['deadline_epoch']-time.time()
        if remaining<=0:raise TimeoutError('Original final-evaluation window exhausted')
        with (folder/'helper.log').open('a') as log:
            process=subprocess.Popen(command,stdout=log,stderr=log,start_new_session=True)
            try:code=process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                if not terminate_host_tree(source, process.pid, host_python=native.get('host_python')):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=3);raise
        receipt=folder/'RECEIPT.json'
        if code or not receipt.is_file():raise ValueError('Host final scorer failed; preserve its original evidence')
        outcome.update(status='evaluated',receipt=str(receipt))
    except (OSError,ValueError,TimeoutError,subprocess.TimeoutExpired) as error:
        outcome.update(status='failed',reason=str(error),evidence=str(folder))
    result=read_json(controller.root/'RESULT.json');result['final_evaluation']=outcome
    write_json(controller.root/'RESULT.json',result)
