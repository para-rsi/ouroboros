"""Executor dispatch, workspaces, and line cleanup."""

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from rsi_agent.bridge import read_json, write_json
from rsi_agent.director_artifacts import snapshot
from rsi_agent.director_inputs import positive
from rsi_agent.director_native import stop_owned
from rsi_agent.director_outcomes import TERMINAL, failure
from rsi_agent.plugins.transport_recovery import native_session

TASK_FIELDS = {'id', 'question', 'hypothesis', 'startpoint', 'metrics', 'rules',
               'budget', 'return_conditions', 'boundaries'}


def default_gpu_workspace_root(controller):
    explicit = controller.config.get('native', {}).get('workspace_root')
    if explicit:
        return Path(explicit)
    if not controller.config['budget'].get('gpu_seconds', 0):
        return None
    env_file = controller.config.get('mcp', {}).get('host_environment_file')
    if env_file and Path(env_file).is_file():
        host_env = read_json(env_file)
        if str(host_env.get('RSI_GPU_SHARED_WORKSPACE', '')).lower() in ('1', 'true', 'yes', 'on') and host_env.get('RSI_REMOTE_LOCAL_BASE'):
            return Path(host_env['RSI_REMOTE_LOCAL_BASE']) / 'workspaces'
        pools = host_env.get('RSI_GPU_REMOTE_POOLS')
        if isinstance(pools, str):
            try:
                pools = json.loads(pools)
            except ValueError:
                pools = None
        if isinstance(pools, dict):
            local_bases = {str(Path(cfg['local_base'])) for cfg in pools.values()
                           if isinstance(cfg, dict) and cfg.get('shared_workspace') and cfg.get('local_base')}
            if len(local_bases) == 1:
                return Path(next(iter(local_bases))) / 'workspaces'
    return controller.root / 'gpu-workspaces'


def shared_cache_root(controller):
    if controller.config['condition'] == 'I':
        return None
    ws_root = controller.default_gpu_workspace_root()
    return (Path(ws_root).parent / 'shared-cache') if ws_root is not None else (controller.root / 'shared-cache')


def _archive_children_counts(controller):
    plugin = controller.plugins.get('archive_lineage')
    return plugin.children_counts(controller.state) if plugin is not None else {}


def _inspiration_records(controller, inspiration_ids):
    plugin = controller.plugins.get('deanchor_inspirations')
    return plugin.inspiration_records(controller, inspiration_ids) if plugin is not None else []


def dispatch(controller, task):
    if not isinstance(task, dict) or not TASK_FIELDS <= task.keys() or not isinstance(task.get('budget'), dict):
        raise ValueError('Incomplete task contract')
    if not isinstance(task.get('startpoint'), str) or not task['startpoint']:
        raise ValueError('Task startpoint must be a path string')
    tid = task['id']
    if not isinstance(tid, str) or not tid or tid.startswith('director-') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in tid):
        raise ValueError('Use a simple task id')
    old = controller.state['tasks'].get(tid)
    if old:
        if old['task'] != task:
            raise ValueError('Task id already identifies different work')
        return  # Repeated report/decision cannot silently restart an executor.
    if controller.config['condition'] == 'D' and (controller.state['phase'] == 'closeout' or controller.budget.closeout_active()):
        raise ValueError('Closeout reserve: new research dispatch is closed')
    occupied = sum(e['status'] in ('pending', 'running', 'evaluating') for e in controller.state['tasks'].values())
    if occupied >= controller.config['max_executors']:
        raise ValueError('Active executor limit reached')
    line=task.get('line_id',tid)
    if any(e['status'] in ('pending','running','evaluating') and e['task'].get('line_id',e['task']['id'])==line
           for e in controller.state['tasks'].values()):
        raise ValueError('An active hypothesis line already exists; continue it rather than opening a parallel duplicate')
    if not positive(task['budget'].get('seconds')):
        raise ValueError('Every executor needs a bounded allocation within the parent deadline')
    if 'api_usd_cap' in task['budget']:
        raise ValueError('Use task.budget.api_usd_limit for the enforced per-line API dollar allocation; api_usd_cap is not a budget field')
    if controller._is_competition() and task['budget'].get('api_usd_limit') == 0:
        task['budget'].pop('api_usd_limit', None)
    if controller.config['backend']=='native' and task['budget'].get('api_usd_limit')==0:
        raise ValueError('A native Executor needs API dollars for its control model even when it uses no solution API. Set a positive api_usd_limit or omit it to share the group budget; zero prevents the Executor from thinking')
    for key in ('model_requests', 'request_bytes'):
        limit = task['budget'].get(key)
        total = controller.config['budget'].get(key)
        if limit is not None and (total is None or type(limit) is not int or limit <= 0 or limit > total):
            raise ValueError('Executor allocation exceeds the whole-system budget: ' + key)
        if controller.config['condition'] == 'I' and total is not None and limit != total // controller.config['max_executors']:
            raise ValueError('I instances require fixed equal request/byte allocations without transfer')
    if task['budget'].get('api_usd_limit') is not None and controller.config['budget'].get('api_usd_limit') is None:
        raise ValueError('Time-only runs allocate seconds, not per-line API dollars')
    if controller.budget.api_enabled:
        total=controller.config['budget'].get('api_usd_limit')
        dollars=task['budget'].get('api_usd_limit')
        if controller.config['condition']=='I' and total is not None:
            share=total/controller.config['max_executors']
            if dollars is not None and dollars!=share:
                raise ValueError('I instances require fixed equal API dollar allocations without transfer')
            task['budget']['api_usd_limit']=share
        elif dollars is not None and (type(dollars) not in (int,float) or not math.isfinite(dollars) or
                                      dollars<0 or (total is not None and dollars>total)):
            raise ValueError('Executor API dollar allocation exceeds the shared budget')
    gpu_total=controller.config['budget'].get('gpu_seconds',0)
    gpu_limit=task['budget'].get('gpu_seconds')
    if gpu_limit is not None and (type(gpu_limit) is not int or not 0 <= gpu_limit <= gpu_total):
        raise ValueError('Executor GPU allocation exceeds the group budget')
    if controller.config['condition']=='I' and gpu_limit is not None and gpu_limit!=gpu_total//controller.config['max_executors']:
        raise ValueError('I instances require fixed equal GPU allocations without transfer')
    common = (controller.root / 'inputs/startpoint').resolve()
    allowed = {str(Path(controller.config['task']['startpoint']).resolve()): common, str(common): common}
    if controller.config['condition'] != 'I':
        zoo_snap = (controller.root / 'inputs/zoo').resolve()
        zoo_orig = Path(controller.config['inputs']['zoo_path']).resolve() if controller.config['inputs'].get('zoo_path') else None
        if (zoo_snap / 'INDEX.json').is_file():
            try:
                for fam in read_json(zoo_snap / 'INDEX.json').get('families', []):
                    ws_rel = fam.get('workspace_rel')
                    if not ws_rel:
                        continue
                    snap_ws = (zoo_snap / ws_rel).resolve()
                    if snap_ws.is_dir():
                        allowed[str(snap_ws)] = snap_ws
                        if zoo_orig is not None:
                            allowed[str((zoo_orig / ws_rel).resolve())] = snap_ws
            except (OSError, ValueError, TypeError):
                pass
    candidate_by_source = {}
    # A new route can start from the common baseline, a returned artifact, or a terminal line's workspace.
    for t_id, t_entry in controller.state['tasks'].items():
        if controller.config['condition'] == 'I' and t_id != tid:
            continue
        ws = Path(t_entry['workspace']).resolve()
        if t_entry.get('status') in TERMINAL and ws.is_dir():
            allowed[str(ws)] = ws
        result = t_entry.get('return') or {}
        cand = result.get('candidate')
        if isinstance(cand, dict) and cand.get('path'):
            c_dir = Path(cand['path']).resolve().parent
            orig_dir = Path(cand['original_path']).resolve().parent if cand.get('original_path') else None
            target_dir = ws if ws.is_dir() else (orig_dir if orig_dir and orig_dir.is_dir() else c_dir)
            allowed[str(c_dir)] = target_dir
            if orig_dir:
                allowed[str(orig_dir)] = target_dir
    for record in controller.state.get('candidates', []):
        if controller.config['condition'] == 'I' and record['task_id'] != tid:
            continue
        cand = (record.get('return') or {}).get('candidate')
        if not isinstance(cand, dict) or not cand.get('path'):
            continue
        c_dir = Path(cand['path']).resolve().parent
        orig_dir = Path(cand['original_path']).resolve().parent if cand.get('original_path') else None
        t_entry = controller.state['tasks'].get(record['task_id'])
        ws = Path(t_entry['workspace']).resolve() if t_entry else None
        if record.get('source') == 'host_qualified_startpoint':
            target_dir = common
        else:
            target_dir = ws if ws and ws.is_dir() else (orig_dir if orig_dir and orig_dir.is_dir() else c_dir)
        allowed[str(c_dir)] = target_dir
        if orig_dir:
            allowed[str(orig_dir)] = target_dir
        if record.get('id'):
            for key in (str(c_dir), str(orig_dir) if orig_dir else None, str(ws) if ws else None):
                if key and key not in (str(common), str(Path(controller.config['task']['startpoint']).resolve())):
                    candidate_by_source[key] = record['id']
    sp_raw = Path(task['startpoint'])
    source = str((sp_raw if sp_raw.is_absolute() else (controller.root / sp_raw)).resolve())
    if source not in allowed:
        raise ValueError('Startpoint is not a common input or an explicitly returned candidate directory')
    resolved_source = allowed[source]
    entry = {'task': task, 'status': 'pending', 'source': str(resolved_source),
             'workspace_copy': resolved_source != common,
             'session': str(uuid.uuid4()), 'workspace': str(controller.root / 'tasks' / tid / 'workspace')}
    controller.plugins.dispatch_hook('on_dispatch', controller, task, entry, allowed, candidate_by_source)
    parent_id = candidate_by_source.get(source)
    if parent_id:
        entry['inherited_candidate_id'] = parent_id
        entry['plan_followup_candidate_id'] = parent_id
    if task.get('followup_candidate_id'):
        followup=next((r for r in controller.state.get('candidates',[]) if r.get('id')==task['followup_candidate_id']),None)
        if followup is None or (controller.config['condition']=='I' and followup['task_id']!=tid):
            raise ValueError('Plan followup must identify an accessible saved candidate')
        entry['plan_followup_candidate_id']=followup['id']
    workspace_root = controller.default_gpu_workspace_root()
    if workspace_root:
        # Reuse the session UUID: remote IDs stay unique, lowercase and
        # bounded even when the run/task names contain capitals or '_'.
        name=tid[:24].lower().replace('_','-')+'-'+entry['session']
        entry['workspace'] = str(Path(workspace_root) / name)
    occupied_slots = {e.get('cpu_slot') for e in controller.state['tasks'].values() if e['status'] in ('pending', 'running', 'evaluating')}
    entry['cpu_slot'] = next(slot for slot in range(controller.config['max_executors']) if slot not in occupied_slots)
    controller.state['tasks'][tid] = entry
    controller.budget.owner_limits[tid] = task['budget']
    if hasattr(controller, 'mark_help_requests_resumed'):
        controller.mark_help_requests_resumed(task, entry)
    controller.save()  # Ownership is durable before launching anything.
    controller.event('dispatch', {'task': task})


def start_pending(controller):
    native = controller.config.get('native', {})
    for tid, entry in controller.state['tasks'].items():
        if entry['status'] != 'pending':
            continue
        if 'transport_retry_at' in entry:
            now = time.time()
            if now >= entry['deadline_epoch'] or tid in controller.budget.denied_owners or controller.budget.exhausted():
                why = 'allocation_deadline' if now >= entry['deadline_epoch'] else 'model_allocation_exhausted'
                controller.finish_return(tid, entry, failure(tid, why, 'budget_exhausted'))
                continue
            if now < entry['transport_retry_at']:
                continue
            entry.pop('transport_retry_at')
        work = Path(entry['workspace'])
        try:
            snapshot(
                entry['source'],
                work,
                workspace_copy=entry.get('workspace_copy', False),
                allow_readonly_symlinks=controller._allow_readonly_symlinks(),
                forbidden_symlink_roots=controller._forbidden_symlink_roots(),
            )
        except ValueError as error:
            controller.finish_return(tid, entry, failure(tid, str(error)))
            continue
        binding = controller.config.get('mcp', {}).get('binding', {})
        gpu_mib = binding.get('gpu_mib', 0)
        mid_slots = controller.mid_max_slots()
        if gpu_mib or mid_slots > 0:
            split_gpu_budget = binding.get(
                'split_gpu_job_budget_by_executors',
                controller.config.get(
                    'split_gpu_job_budget_by_executors',
                    controller.config['backend'] == 'native' and controller.config['max_executors'] >= 2,
                ),
            )
            divisor = (controller.config['max_executors']
                       if (controller.config['condition'] == 'I' or (controller.config['condition'] == 'D' and split_gpu_budget))
                       else 1)
            gpu_threads = binding.get('gpu_job_threads', native.get('gpu_threads',
                binding['gpu_job_threads_budget'] // divisor if 'gpu_job_threads_budget' in binding else 16))
            gpu_memory = binding.get('gpu_job_memory_gib', native.get('gpu_memory_gib',
                binding['gpu_job_memory_gib_budget'] // divisor if 'gpu_job_memory_gib_budget' in binding else 128))
            write_json(work/'control/JOB.json', {'resource_owner': work.name,
                'threads': max(1, gpu_threads), 'memory_gib': max(1, gpu_memory),
                'cpu_slot': native.get('gpu_cpu_slot'),
                'gpu_mib': gpu_mib,
                'gpu_host': binding.get('gpu_host'), 'max_mid': mid_slots, 'max_final': 0})
            data = native.get('data_path')
            if data and not (work/'data').exists():
                (work/'data').symlink_to(Path(data).resolve(), target_is_directory=True)
        write_json(work / 'TASK.json', entry['task'])
        entry.setdefault('deadline_epoch', min(controller.research_deadline(),
                                              time.time() + entry['task']['budget']['seconds']))
        if controller.config['condition'] == 'D' and controller.config.get('closeout', {}).get('seconds', 0):
            entry['deadline_epoch'] = min(entry['deadline_epoch'], controller.config['budget']['deadline_epoch'] - controller.config['closeout']['seconds'])
        if not entry.get('delivery_only') and 'research_cutoff_epoch' not in entry:
            wrap_reserve = controller._task_wrap_up_reserve_seconds(entry['task']['budget']['seconds'])
            if wrap_reserve > 0 and (entry['deadline_epoch'] - time.time()) > wrap_reserve + 15.0:
                entry['full_deadline_epoch'] = entry['deadline_epoch']
                entry['research_cutoff_epoch'] = entry['deadline_epoch'] - wrap_reserve
        inputs_view = read_json(controller.root / 'inputs/manifest.json')
        context = {'task': entry['task'], 'global_task': controller.config['task'],
                   'inputs': inputs_view, 'execution_startpoint': str(work),
                   'return_path': str(work / 'RETURN.json'), 'remaining_budget': controller.budget_context(),
                   'frozen_method_entries': controller.method_entries(),
                   'previous_checkpoint': entry.get('return') if entry.get('resume_pending') else None,
                   'continuation_instruction': {
                       'output_length': '上次回复达到单次输出上限而截断。先核对已有文件和作业，不重做已完成工作；把较长代码与返回拆成小段保存，收尾时先用脚本写精简RETURN.json（控制在2KB内）并缩短最终回复推理与正文，再继续。原输出上限、截止和请求总额不变。',
                       'structured_output_missing': '上次回传为空。核对已有文件和作业回执，写入完整的 RETURN.json，再用简短 JSON 回传。本次只补交，沿用原截止和预算。',
                       'subscription_quota': 'Codex 订阅配额触发冷却，已自动切换至备用模型在同一工作区继续。先核对已有文件、代码与后台 GPU 作业回执，直接续接进度，不重做已完成工作。',
                   }.get(entry.get('return', {}).get('native_interruption')),
                   'research_stop_policy': controller.config.get('research_stop_policy', 'agent-decides'),
                   'delivery_only': entry.get('delivery_only',False),
                   'delivery_instruction': ('任务进入收尾窗（只收尾）：先核对现有文件、候选与后台作业回执，将当前最好有效产物用 save_candidate 入档，写出简明 HANDOFF.md（<=2KB，说明已有文件与下一步）并提交精简 RETURN.json。不要开展新实验、训练或额外资源作业。本回合只使用文件工具。' if entry.get('delivery_only') else None),
                   'deadline_epoch': entry['deadline_epoch'], 'condition': controller.config['condition']}
        controller.plugins.dispatch_hook('on_build_executor_context', controller, tid, entry, work, context)
        goal_file = controller.root / 'inputs/GOAL.md'
        if goal_file.is_file():
            context['goal_md'] = goal_file.read_text(encoding='utf-8')
        if controller._is_competition():
            prior_docs = controller._collect_prior_findings_docs(deanchor=bool(entry.get('deanchor')))
            if prior_docs:
                context['prior_findings_docs'] = prior_docs
        if controller.config['condition'] == 'D' or controller._is_competition():
            r_dir = controller._research_store_dir()
            r_dir.mkdir(parents=True, exist_ok=True)
            context['research_archive_dir'] = str(r_dir)
            _, r_md = controller._research_archive_summary()
            if r_md:
                context['research_archive_md'] = r_md
            linked_r_md = controller._collect_linked_research_briefs(entry)
            if linked_r_md:
                context['linked_research_briefs_md'] = linked_r_md
            orient_p = controller._ensure_orientation_skeleton()
            context['orientation_path'] = str(orient_p)
            try:
                context['orientation_md'] = orient_p.read_text(encoding='utf-8')
            except OSError:
                pass
            cards, cards_md = controller._collect_handoff_cards(entry)
            if cards:
                context['handoff_cards'] = [{'label': c['label'], 'path': c['path']} for c in cards]
                context['handoff_cards_md'] = cards_md
        board_file = controller._board_path()
        if board_file.is_file():
            context['shared_board_path'] = str(board_file)
            context['shared_board_tail'] = board_file.read_text(encoding='utf-8')[-3000:]
        if controller.config['backend'] == 'native':
            context['save_candidate'] = {
                'command':['python3','-B',str(Path(native['host_source'])/'rsi-host'),
                           'save-candidate','--request','SAVE.json'],
                'request':{'workspace':str(work),'task_id':tid,
                           'candidate':'DEVELOPMENT_PREDICTIONS','delivery_path':'COMPLETE_DELIVERY_DIRECTORY',
                           'action':'checkpoint'},
                'scope':'Register existing outputs at the end of the prediction script; Host scoring/qualification still required.'}
        if controller.config.get('solution_api'):
            context['task_inference_api']={'virtual_base':'http://model.rsi/task-api',
                'guide':controller.config['solution_api'].get('guide'),
                'purpose':'Task sample prediction/data generation only; report a forecast first, costs separate from control calls; final output must remain offline.'}
        if context['previous_checkpoint'] is None and entry.get('plan_followup_candidate_id'):
            parent=next(r for r in controller.state['candidates'] if r.get('id')==entry['plan_followup_candidate_id'])
            context['previous_checkpoint']=parent['return']
        # I never receives other investigators' current findings or per-role metadata.
        if controller.config['condition'] == 'I':
            own = [r for r in controller.budget.data['requests'] if r['owner'] == tid]
            context['remaining_budget'] = {'allocation': entry['task']['budget'],
                'spent': {'model_requests': len(own), 'request_bytes': sum(r['request_bytes'] for r in own)},
                'deadline_epoch': entry['deadline_epoch'],
                'seconds': max(0, entry['deadline_epoch'] - time.time())}
        if context['previous_checkpoint'] is not None:
            context['previous_checkpoint']={**context['previous_checkpoint'],
                'research_progress':controller.research_progress(tid if controller.config['condition'] in ('S','I') else None),
                'followup_candidate_id':entry.get('plan_followup_candidate_id')}
        if controller._is_competition():
            mid_p = controller._mid_plugin()
            g = mid_p.prompt_guidance('executor', controller) if mid_p is not None else None
            extra_guidance = [g] if g else []
        else:
            extra_guidance = [g for g in controller.plugins.dispatch_hook('prompt_guidance', 'executor', controller) if g]
        role_text = (controller.root / 'inputs/executor_role.md').read_text()
        if extra_guidance:
            role_text = role_text + '\n\n' + '\n\n'.join(extra_guidance)
        if controller._is_competition():
            prompt = controller._render_competition_prompt(role_text, context)
        else:
            prompt = role_text + '\n' + json.dumps(context, ensure_ascii=False)
        fixture = controller.config.get('simulation', {}).get('tasks', {}).get(tid)
        if isinstance(fixture, list):
            fixture = fixture[entry.get('native_invocations', 0)]
        entry.pop('resume_pending', None)
        controller.start(tid, 'executor', work, prompt, work / 'RETURN.json', entry, fixture)


def _scan_partial_workspace_files(workspace_path, limit=8):
    """Bounded scan of reusable artifacts left behind in a partial/timed-out workspace."""
    if not workspace_path:
        return []
    root = Path(workspace_path)
    if not root.is_dir():
        return []
    skip_dirs = {'.agent-home', 'control', 'artifacts', '__pycache__', '.git', '.agents', 'logs', 'mid-staging'}
    skip_files = {
        'TASK.json', 'RETURN.json', 'SAVE.json', 'CANDIDATE_CHECKPOINT.json',
        'GPU_REQUEST.json', 'GPU_RESPONSE.json', 'GPU_CONTROL_REQUEST.json',
        'GPU_CONTROL_RESPONSE.json', 'MID_FEEDBACK.json', 'checks.json',
    }
    keep_exts = {'.py', '.pkl', '.npz', '.npy', '.pt', '.pth', '.ckpt', '.csv', '.parquet', '.json', '.joblib', '.onnx', '.md'}
    found = []
    root_depth = len(root.parts)
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            cur = Path(dirpath)
            depth = len(cur.parts) - root_depth
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and not d.startswith('.'))
            if depth >= 3:
                dirnames[:] = []
            for fname in sorted(filenames):
                if fname in skip_files or fname.startswith('.'):
                    continue
                if Path(fname).suffix.lower() not in keep_exts:
                    continue
                found.append(str((cur / fname).relative_to(root)))
                if len(found) >= limit:
                    return found
    except OSError:
        pass
    return found


def _task_wrap_up_reserve_seconds(controller, budget_seconds):
    raw = controller.config.get('task_wrap_up_seconds')
    if raw is not None:
        reserve = max(0.0, float(raw))
    elif controller._is_competition() and budget_seconds >= 600:
        reserve = min(300.0, max(120.0, round(float(budget_seconds) * 0.12)))
    else:
        reserve = 0.0
    if reserve <= 0.0 or budget_seconds <= 0:
        return 0.0
    return min(reserve, float(budget_seconds) * 0.45)


def _enter_task_wrap_up(controller, tid, entry, process):
    """Transition a running task into a short file-only delivery_only wrap-up turn before hard deadline."""
    stop_owned(entry, process)
    if controller.config['budget'].get('gpu_seconds', 0):
        controller.close_gpu_jobs(f"GPU_WRAPUP-{tid}-{entry.get('native_invocations', 0)}.json", workspaces=[entry['workspace']])
    actual = native_session(entry['evidence']) if entry.get('evidence') else None
    if actual:
        entry.update(session=actual, resume=True)
    output = Path(entry.get('output', Path(entry['workspace']) / 'RETURN.json'))
    if output.exists() and entry.get('evidence'):
        archive = Path(entry['evidence']) / 'RETURN.research-end.json'
        if not archive.exists():
            shutil.copyfile(output, archive)
        output.unlink()
    entry.pop('transport_retry_at', None)
    entry.pop('transport_retry_delay', None)
    full_dl = entry.get('full_deadline_epoch') or entry['deadline_epoch']
    entry.update(
        status='pending',
        delivery_only=True,
        resume_pending=True,
        wrap_up_triggered=True,
        deadline_epoch=full_dl,
    )
    controller.event('task.wrap_up_started', {
        'task_id': tid,
        'remaining_seconds': round(max(0.0, full_dl - time.time()), 1),
        'native_invocations': entry.get('native_invocations', 0),
    })
    controller.save()


def close_gpu_jobs(controller, name, workspaces=None):
    if controller.config['backend']!='native' or not controller.config['budget'].get('gpu_seconds'):
        return
    whole_group=workspaces is None
    workspaces=list(workspaces or [e['workspace'] for e in controller.state['tasks'].values()])
    owners={tid for tid,e in controller.state['tasks'].items() if e['workspace'] in workspaces}
    ledger=controller.root/'control/GPU_BUDGET.json'
    if ledger.exists():
        # Replay/qualification workspaces also charge the originating owner.
        workspaces += [r['workspace'] for r in read_json(ledger).get('jobs',{}).values()
                       if r.get('reserved_seconds',0)>0 and (whole_group or r.get('owner') in owners)]
    workspaces=list(dict.fromkeys(w for w in workspaces if Path(w).exists()))
    if not workspaces:return
    output=controller.root/'control'/name
    python=controller.config['native'].get('host_python') or controller.config['native'].get('python') or sys.executable
    argv=[python,str(Path(controller.config['native']['host_source'])/'rsi-host'),
          'close-gpu-jobs','--output',str(output)]
    for workspace in workspaces:argv.extend(['--workspace',workspace])
    environment=controller.config.get('mcp',{}).get('host_environment_file')
    if environment:argv.extend(['--environment-file',environment])
    try:
        result=subprocess.run(argv,capture_output=True,text=True,timeout=90)
        if result.returncode!=0 and not output.exists():
            write_json(output,{'status':'unknown','exit_code':result.returncode,
                'stderr':(result.stderr or '')[-300:],
                'reason':'Owned GPU reservations are retained until their terminal state is observed'})
        controller.event('gpu.closeout',{'receipt':str(output),'exit_code':result.returncode})
        receipt=read_json(output) if output.exists() else {}
        return {'receipt':str(output),'exit_code':result.returncode,
                'status':receipt.get('status'),'unknown_jobs':receipt.get('unknown_jobs')}
    except (OSError,subprocess.TimeoutExpired) as error:
        write_json(output,{'status':'unknown','error_type':type(error).__name__,
            'reason':'Owned GPU reservations are retained until their terminal state is observed'})
        return {'receipt':str(output),'status':'unknown','error_type':type(error).__name__}
