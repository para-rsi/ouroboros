"""Director turns, session telemetry, rotation, and transport resumption."""

import json
from pathlib import Path
import time
import uuid

from rsi_agent import director_views
from rsi_agent.bridge import read_json
from rsi_agent.director_native import stop_owned
from rsi_agent.plugins.transport_recovery import defer_transport_retry, native_session

DEFAULT_DIRECTOR_SESSION_MAX_INPUT_TOKENS = 500_000
DEFAULT_DIRECTOR_SESSION_MAX_WINDOW_FRACTION = 0.60
DEFAULT_DIRECTOR_SESSION_MAX_TURNS = 64
DEFAULT_DIRECTOR_COMPACTION_LOOP_LIMIT = 2


def _find_codex_rollout_file(workspace, session_id):
    """Locate the active Codex rollout JSONL file for session_id under workspace/.agent-home/sessions."""
    if not workspace or not session_id:
        return None
    sess_dir = Path(workspace) / '.agent-home' / 'sessions'
    if not sess_dir.is_dir():
        return None
    needle = str(session_id)
    matches = []
    try:
        for path in sess_dir.rglob('*.jsonl'):
            if needle in path.name and path.is_file():
                try:
                    matches.append((path.stat().st_mtime_ns, path))
                except OSError:
                    continue
    except OSError:
        return None
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    return matches[0][1]


def _inspect_codex_rollout(rollout_path):
    """Extract compaction count and single-request context token stats from a Codex rollout JSONL."""
    info = {
        'rollout_path': str(rollout_path) if rollout_path else None,
        'compaction_count': 0,
        'last_input_tokens': None,
        'max_input_tokens': None,
        'model_context_window': None,
    }
    if not rollout_path:
        return info
    path = Path(rollout_path)
    if not path.is_file():
        return info
    try:
        raw_lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return info
    for line in raw_lines:
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        ev_type = ev.get('type')
        payload = ev.get('payload') if isinstance(ev.get('payload'), dict) else {}
        p_type = payload.get('type')
        if ev_type == 'compacted' or p_type in ('compacted', 'context_compacted'):
            info['compaction_count'] += 1
        elif p_type == 'token_count' and isinstance(payload.get('info'), dict):
            tinfo = payload['info']
            cw = tinfo.get('model_context_window')
            if isinstance(cw, int) and cw > 0:
                info['model_context_window'] = cw
            lu = tinfo.get('last_token_usage')
            if isinstance(lu, dict):
                inp = lu.get('input_tokens')
                # Ignore Codex's synthetic post-compaction 0-input marker so real context length is preserved.
                if isinstance(inp, int) and inp > 0:
                    info['last_input_tokens'] = inp
                    if info['max_input_tokens'] is None or inp > info['max_input_tokens']:
                        info['max_input_tokens'] = inp
    return info


def _is_codex_compaction_error(evidence_dir):
    """Detect Codex remote compaction failure in native evidence events/RESULT."""
    if not evidence_dir:
        return False
    root = Path(evidence_dir)
    for fname in ('RESULT.json', 'events.jsonl'):
        p = root / fname
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding='utf-8', errors='replace').lower()
        except OSError:
            continue
        if 'remote compact' in text or 'error running remote compact' in text:
            return True
    return False


def _live_codex_session_id(evidence_dir, fallback_session=None):
    """Resolve live Codex thread/session ID from EXIT/NATIVE_SESSION or streaming events.jsonl."""
    if evidence_dir:
        resolved = native_session(evidence_dir)
        if resolved:
            return resolved
        ev_path = Path(evidence_dir) / 'events.jsonl'
        if ev_path.is_file():
            try:
                with ev_path.open('r', encoding='utf-8', errors='replace') as fh:
                    for idx, line in enumerate(fh):
                        if idx >= 32:
                            break
                        if 'thread.started' not in line:
                            continue
                        try:
                            ev = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(ev, dict) and ev.get('type') == 'thread.started' and ev.get('thread_id'):
                            return str(ev['thread_id'])
            except OSError:
                pass
    return fallback_session


def _director_session_reuse_enabled(controller):
    default_reuse = (controller.config['backend'] == 'native')
    return bool(controller.config.get('director_session_reuse', default_reuse))


def _director_session_token_limit(controller, model_context_window=None):
    raw_max = controller.config.get('director_session_max_input_tokens', DEFAULT_DIRECTOR_SESSION_MAX_INPUT_TOKENS)
    if raw_max is None or int(raw_max) <= 0:
        limit = None
    else:
        limit = int(raw_max)
    raw_frac = controller.config.get('director_session_max_window_fraction', DEFAULT_DIRECTOR_SESSION_MAX_WINDOW_FRACTION)
    if isinstance(model_context_window, int) and model_context_window > 0 and raw_frac is not None:
        try:
            frac = float(raw_frac)
        except (TypeError, ValueError):
            frac = 0.0
        if 0.0 < frac < 1.0:
            window_cap = int(model_context_window * frac)
            if window_cap > 0:
                limit = window_cap if limit is None else min(limit, window_cap)
    return limit


def _director_rotation_reason(controller, prev_ds, max_reuse_turns):
    """Return (reason, effective_token_limit) if prev_ds should rotate to a fresh session."""
    limit = controller._director_session_token_limit(prev_ds.get('model_context_window'))
    if prev_ds.get('compacted_in_turn') or int(prev_ds.get('compaction_count') or 0) > 0:
        return ('codex_compacted', limit)
    measured_in = max(int(prev_ds.get('last_input_tokens') or 0), int(prev_ds.get('max_input_tokens') or 0))
    if limit is not None and measured_in >= limit:
        return ('input_tokens_threshold', limit)
    if int(prev_ds.get('turns', 0)) >= max_reuse_turns:
        return ('max_turns', limit)
    return (None, limit)


def _collect_director_session_telemetry(controller, director, actual_sess):
    """Collect single-request context tokens & compaction count from Codex rollout (or gateway ledger)."""
    workspace_dir = director.get('workspace') or (controller.root / 'director' / 'workspace')
    rollout_path = _find_codex_rollout_file(workspace_dir, actual_sess)
    tele = _inspect_codex_rollout(rollout_path)
    if tele['last_input_tokens'] is None:
        owner = director.get('owner')
        if owner and hasattr(controller, 'budget') and isinstance(controller.budget.data.get('requests'), list):
            for req in controller.budget.data['requests']:
                if not isinstance(req, dict) or req.get('owner') != owner:
                    continue
                usage = req.get('usage') if isinstance(req.get('usage'), dict) else {}
                raw_in = usage.get('input_tokens')
                if isinstance(raw_in, int):
                    cache_r = usage.get('cache_read_input_tokens')
                    cache_c = usage.get('cache_creation_input_tokens')
                    inp = raw_in + (cache_r if isinstance(cache_r, int) else 0) + (cache_c if isinstance(cache_c, int) else 0)
                else:
                    inp = None
                if isinstance(inp, int) and inp > 0:
                    tele['last_input_tokens'] = inp
                    if tele['max_input_tokens'] is None or inp > tele['max_input_tokens']:
                        tele['max_input_tokens'] = inp
    baseline = int(director.get('baseline_compacts') or 0)
    tele['compacted_in_turn'] = tele['compaction_count'] > baseline
    tele['new_compacts'] = max(0, tele['compaction_count'] - baseline)
    return tele


def _director_compaction_loop_check(controller, director, *, throttle_seconds=2.0):
    """Monitor active Director rollout for >=N Codex compactions inside one decision turn."""
    if not director or director.get('status') != 'running':
        return None
    now = time.time()
    if throttle_seconds > 0 and (now - float(director.get('_last_compaction_poll') or 0.0)) < throttle_seconds:
        return None
    director['_last_compaction_poll'] = now
    limit = int(controller.config.get('director_compaction_loop_limit', DEFAULT_DIRECTOR_COMPACTION_LOOP_LIMIT) or 0)
    if limit < 1:
        return None
    sess = _live_codex_session_id(director.get('evidence'), director.get('session'))
    workspace_dir = director.get('workspace') or (controller.root / 'director' / 'workspace')
    rollout_path = _find_codex_rollout_file(workspace_dir, sess)
    if rollout_path is None:
        return None
    info = _inspect_codex_rollout(rollout_path)
    baseline = int(director.get('baseline_compacts') or 0)
    new_compacts = max(0, info['compaction_count'] - baseline)
    if new_compacts >= limit:
        return {
            'session': sess,
            'rollout_path': str(rollout_path),
            'baseline_compacts': baseline,
            'total_compacts': info['compaction_count'],
            'new_compacts': new_compacts,
            'limit': limit,
            'last_input_tokens': info['last_input_tokens'],
        }
    return None


def start_director(controller):
    number = controller.state['director_invocations']
    controller.state['director_invocations'] += 1
    owner = 'director-' + str(number)
    reuse_enabled = controller._director_session_reuse_enabled()
    max_reuse_turns = int(controller.config.get('director_session_max_turns', DEFAULT_DIRECTOR_SESSION_MAX_TURNS))
    archive_dir = controller.root / 'director' / owner
    archive_dir.mkdir(parents=True, exist_ok=True)
    if reuse_enabled:
        work = controller.root / 'director' / 'workspace'
        work.mkdir(parents=True, exist_ok=True)
        output = work / f'DECISION-{number}.json'
    else:
        work = archive_dir
        output = work / 'DECISION.json'
    feedback = {tid: controller.task_feedback(tid, e)
                for tid, e in controller.state['tasks'].items()}
    for view in feedback.values():
        view['task']={k:v for k,v in view['task'].items() if k in ('id','line_id','question','hypothesis','startpoint','budget','executor_tier','family','deanchor','inspiration_ids','required_artifacts')}
        for key in ('question','hypothesis'):
            if key in view['task']:view['task'][key]=str(view['task'][key])[:400]
        for key in ('return','previous_return'):view[key]=controller.compact_return(view[key])
    decisions={key:{'id':key,'action':d['action'],'based_on_revision':d['based_on_revision'],
        'reason':d['reason'][:320],'task_ids':d.get('task_ids',[t['id'] for t in d.get('tasks',[])])}
        for key,d in controller.state['decisions'].items()}
    context = {'task': controller.config['task'], 'inputs': read_json(controller.root / 'inputs/manifest.json'),
               'feedback': feedback, 'remaining_budget': controller.budget_context(),
               'frozen_method_entries': controller.method_entries(), 'revision': controller.state['revision'],
               'phase': controller.state['phase'], 'closeout': controller.config.get('closeout', {}),
               'live_state_path': str(controller.root / 'live/STATE.json'),
               'live_budget_path': str(controller.root / 'live/COST.json'),
               'previous_decisions': decisions, 'last_rejection': (
                   controller.state.get('last_rejection') if controller.state.get('last_rejection',{}).get('revision') == controller.state['revision']
                   and controller.state.get('last_rejection',{}).get('phase') == controller.state['phase'] else None),
               'deadline_epoch': controller.config['budget']['deadline_epoch'],
               'max_executors': controller.config['max_executors'], 'decision_path': str(output)}
    context['direction_pool']=controller.state.get('direction_pool',[])
    context['feedback_detail_location']={'file':str(controller.root/'live/STATE.json'),
        'task_key':'tasks[task_id]','decisions_key':'decisions[decision_id]',
        'usage':'Read one selected record, not the entire state file.'}
    scores_map = controller._mid_public_score_map() if controller._is_competition() else {}
    ledger_receipts = controller._mid_ledger_receipts() if controller._is_competition() else []
    ranking = controller.rank_candidates(scores=scores_map, ledger_receipts=ledger_receipts) if controller._is_competition() else None
    pool_items = []
    for r in controller._all_candidate_records(scores=scores_map, ledger_receipts=ledger_receipts):
        entry_item = {
            'id': r.get('id'),
            'task_id': r['task_id'],
            **controller.compact_return(r['return']),
        }
        if controller._is_competition():
            lb = (ranking['by_id'].get(r.get('id') or r['task_id']) if ranking else None) or controller._resolve_candidate_lb(
                r['task_id'], r.get('id'), r['return'],
                source=r.get('source'), rec=r, scores=scores_map, ledger_receipts=ledger_receipts,
            )
            entry_item['public_score'] = lb.get('public_score')
            if lb.get('scored_file') or lb.get('default_delivery_file'):
                deliv_id = {
                    'scored_file': lb.get('scored_file'),
                    'scored_sha256': lb['scored_sha256'][:16] if lb.get('scored_sha256') else None,
                    'default_delivery_file': lb.get('default_delivery_file'),
                    'default_delivery_sha256': lb['default_delivery_sha256'][:16] if lb.get('default_delivery_sha256') else None,
                    'file_match': lb.get('file_match'),
                    'scored_file_available': lb.get('scored_file_available'),
                }
                if lb.get('unretrievable_public_score') is not None:
                    deliv_id['unretrievable_public_score'] = lb['unretrievable_public_score']
                entry_item['delivery_identity'] = deliv_id
        pool_items.append(entry_item)
    context['candidate_pool'] = pool_items
    if controller._is_competition():
        if controller.state.get('best_public_score') is not None:
            context['best_public_score'] = controller.state['best_public_score']
        health = controller._exploration_health(scores=scores_map, ranking=ranking)
        timing = controller._mid_timing_facts()
        gran = controller._task_granularity_stats()
        gpu_stats = controller._gpu_idle_stats()
        gpu_extra = {}
        if gpu_stats is not None:
            gpu_extra['gpu_mode'] = gpu_stats['gpu_mode']
            gpu_extra['gpu_wall_seconds'] = gpu_stats['gpu_wall_seconds']
            gpu_extra['gpu_budget_seconds'] = gpu_stats['gpu_budget_seconds']
            if 'gpu_idle_fraction' in gpu_stats:
                gpu_extra['gpu_idle_fraction'] = gpu_stats['gpu_idle_fraction']
                gpu_extra['gpu_idle_pct'] = gpu_stats['gpu_idle_pct']
        context['exploration_health'] = {
            **{
                k: health[k] for k in (
                    'best_candidate', 'target_sota', 'lb_scale_active', 'remaining_gap', 'lb_remaining_gap',
                    'lb_gap_to_public_sota', 'best_dev', 't0_dev', 'runnable_parent_dev',
                    'dev_delta_vs_t0', 'dev_delta_vs_runnable_parent', 'our_best_lb',
                    't0_lb', 'public_sota_lb', 'startpoint_lineage', 'noop_count', 'total_dispatches', 'family_elites', 'ensemble_window',
                )
            },
            **timing,
            'task_granularity': gran,
            **gpu_extra,
        }
    context['research_capacity']=controller.state.get('research_capacity',{})
    context['idle_control_turn_seconds']=controller.config.get('director_idle_turn_seconds',180)
    if controller.config.get('solution_api'):
        context['task_inference_api']={'virtual_base':'http://model.rsi/task-api',
            'guide':controller.config['solution_api'].get('guide'),'cost':str(controller.root/'live/EXPERIMENT_API_COST.json'),
            'purpose':'Available to Executors for task data/model inference; estimates and actual costs separate from research control calls.'}
    context['previous_checkpoint']={'selection':controller.state.get('saved_selection'),
        'research_progress':controller.research_progress()}
    zoo_index_p = controller.root / 'inputs/zoo/INDEX.json'
    if zoo_index_p.is_file():
        try:
            z_idx = read_json(zoo_index_p)
            zoo_root = (controller.root / 'inputs/zoo').resolve()
            context['model_zoo'] = {
                'index_md': str(zoo_root / 'INDEX.md'),
                'metric': z_idx.get('metric'),
                'mode': z_idx.get('mode'),
                'families': [
                    {
                        'family': f.get('family'),
                        'value': f.get('value'),
                        'deanchored': f.get('deanchored'),
                        'candidate_id': f.get('candidate_id'),
                        'source_run': f.get('source_run'),
                        'candidate_path': str(zoo_root / f['candidate_rel']) if f.get('candidate_rel') else None,
                        'delivery_path': str(zoo_root / f['delivery_rel']) if f.get('delivery_rel') else None,
                        'resumable_startpoint': str(zoo_root / f['workspace_rel']) if f.get('workspace_rel') else None,
                    }
                    for f in z_idx.get('families', [])
                ],
            }
        except (OSError, ValueError, TypeError):
            pass
    controller.plugins.dispatch_hook('on_build_director_context', controller, context)
    if not controller._mid_enabled() and 'mid_submissions' not in context:
        context['mid_submissions'] = {
            'enabled': False,
            'mode': 'offline_only',
            'note': 'MID submissions are disabled for this run; judge strictly by official local evaluation receipts and do not wait for MID quota.',
        }
    goal_file = controller.root / 'inputs/GOAL.md'
    if goal_file.is_file():
        context['goal_md'] = goal_file.read_text(encoding='utf-8')
    if controller._is_competition():
        context['two_anchor_brief_md'] = director_views.render_two_anchor_brief(config=controller.config, state=controller.state, ranking=ranking, health=health, budget=context['remaining_budget'], gpu_stats=gpu_stats, mid_feedback=context.get('mid_submissions') or context.get('mid_feedback'), root=controller.root)
        prior_docs = controller._collect_prior_findings_docs()
        if prior_docs:
            context['prior_findings_docs'] = prior_docs
    wake_notice = controller.state.get('idle_wait_wake_notice')
    if isinstance(wake_notice, dict) and wake_notice.get('revision') == controller.state['revision']:
        context['idle_wait_wake_notice'] = dict(wake_notice)
    r_dir = controller._research_store_dir()
    r_dir.mkdir(parents=True, exist_ok=True)
    context['research_archive_dir'] = str(r_dir)
    research_items, research_md = controller._research_archive_summary()
    seen_research_ids = [
        str(it.get('id') or it.get('report_file') or '')
        for it in research_items
        if isinstance(it, dict) and (it.get('id') or it.get('report_file'))
    ]
    if research_md:
        context['research_archive_md'] = research_md
    context['director_notes_path'] = str(controller.root / 'live/DIRECTOR_NOTES.md')
    notes_md = controller._director_notes_markdown()
    if notes_md:
        context['director_notes_md'] = notes_md
        context['director_notes_count'] = len(controller.state.get('director_notes') or [])
    board_file = controller._board_path()
    if board_file.is_file():
        context['shared_board_path'] = str(board_file)
        context['shared_board_tail'] = board_file.read_text(encoding='utf-8')[-3000:]
    if controller._is_competition():
        mid_p = controller._mid_plugin()
        g = mid_p.prompt_guidance('director', controller) if mid_p is not None else None
        extra_guidance = [g] if g else []
    else:
        extra_guidance = [g for g in controller.plugins.dispatch_hook('prompt_guidance', 'director', controller) if g]
        if (context.get('model_zoo') or {}).get('families'):
            extra_guidance.append(
                '模型库与多起点档案（model_zoo）：当前已挂载可复现强基线/历史家族快照，'
                '可将 startpoint 指向 model_zoo.families[*].resumable_startpoint 直接热继承代码与产物，'
                '同时保留 deanchor=true 供白纸绿地探索。具体哪些方向热继承、哪些方向去锚破局以及何时跨族融合，'
                '结合误差切片与残差自主决定。'
            )
    role_text = (controller.root / 'inputs/director_role.md').read_text()
    if extra_guidance:
        role_text = role_text + '\n\n' + '\n\n'.join(extra_guidance)

    provisional = {'director_invocation': number, 'phase': controller.state['phase']}
    next_model_cfg = controller._resolve_model_cfg('director', provisional)
    next_auth = (next_model_cfg.get('auth_mode') if isinstance(next_model_cfg, dict) else None) or controller.config.get('native', {}).get('codex_auth_mode') or 'gateway'
    next_model_name = next_model_cfg.get('name') if isinstance(next_model_cfg, dict) else None
    prev_ds = controller.state.get('director_session') if reuse_enabled else None
    compatible_prev = bool(
        isinstance(prev_ds, dict)
        and prev_ds.get('session')
        and prev_ds.get('auth_mode') == next_auth
        and prev_ds.get('model') == next_model_name
        and prev_ds.get('workspace') == str(work)
    )
    rot_reason, tok_limit = (
        controller._director_rotation_reason(prev_ds, max_reuse_turns)
        if compatible_prev
        else (None, controller._director_session_token_limit(None))
    )
    can_resume = compatible_prev and rot_reason is None
    if compatible_prev and rot_reason is not None:
        controller.event('director.session_rotated', {
            'reason': rot_reason,
            'prev_session': prev_ds.get('session'),
            'turns': prev_ds.get('turns'),
            'last_input_tokens': prev_ds.get('last_input_tokens'),
            'max_input_tokens': prev_ds.get('max_input_tokens'),
            'token_limit': tok_limit,
            'model_context_window': prev_ds.get('model_context_window'),
            'compaction_count': prev_ds.get('compaction_count', 0),
            'compacted_in_turn': bool(prev_ds.get('compacted_in_turn', False)),
        })
    task_sigs = {
        tid: [e.get('status'), e.get('native_invocations', 0), (e.get('return') or {}).get('host_evaluation')]
        for tid, e in controller.state['tasks'].items()
    }
    seen_cand_ids = [r.get('id') for r in controller.state.get('candidates', [])]
    research_count = len(controller.state.get('async_research_jobs') or {})
    if can_resume:
        prev_sigs = prev_ds.get('task_sigs') or {}
        prev_cands = set(prev_ds.get('seen_candidate_ids') or [])
        changed_tids = [tid for tid, sig in task_sigs.items() if prev_sigs.get(tid) != sig]
        active_tasks = {tid: feedback[tid] for tid, e in controller.state['tasks'].items() if e['status'] in ('pending', 'running', 'evaluating')}
        changed_tasks = {tid: feedback[tid] for tid in changed_tids if tid in feedback and tid not in active_tasks}
        new_candidates = [c for c in context['candidate_pool'] if c.get('id') not in prev_cands]
        recent_decs = dict(list(decisions.items())[-3:])
        prev_in = max(int(prev_ds.get('last_input_tokens') or 0), int(prev_ds.get('max_input_tokens') or 0))
        delta_ctx = {
            'delta_update': True,
            'revision': controller.state['revision'],
            'previous_revision': prev_ds.get('last_revision'),
            'phase': controller.state['phase'],
            'closeout': controller.config.get('closeout', {}),
            'decision_path': str(output),
            'live_state_path': str(controller.root / 'live/STATE.json'),
            'live_budget_path': str(controller.root / 'live/COST.json'),
            'director_notes_path': str(controller.root / 'live/DIRECTOR_NOTES.md'),
            'director_notes_count': len(controller.state.get('director_notes') or []),
            'max_executors': controller.config['max_executors'],
            'remaining_budget': context['remaining_budget'],
            'research_capacity': context['research_capacity'],
            'active_tasks': active_tasks,
            'changed_tasks': changed_tasks,
            'new_candidates': new_candidates,
            'candidate_count': len(context['candidate_pool']),
            'recent_decisions': recent_decs,
            'last_rejection': context['last_rejection'],
            'previous_checkpoint': context['previous_checkpoint'],
        }
        if prev_in > 0:
            delta_ctx['session_context_tokens'] = prev_in
        if tok_limit is not None:
            delta_ctx['session_rotation_limit'] = tok_limit
        if tok_limit and prev_in >= int(tok_limit * 0.80):
            delta_ctx['handbook_consolidation_hint'] = (
                f'当前会话上下文已达 {prev_in}/{tok_limit} tokens，接近主动轮换线；'
                '本轮请在 notes_delta 补全未闭环假设、关键实测结论与已证伪死路，下轮开新会话时将自动带入完整 DIRECTOR_NOTES.md 手册。'
            )
        if 'mid_feedback' in context:
            delta_ctx['mid_feedback'] = context['mid_feedback']
        if 'exploration_health' in context:
            delta_ctx['exploration_health'] = context['exploration_health']
        if 'archive_frontier' in context:
            delta_ctx['archive_frontier'] = context['archive_frontier']
        if 'idle_wait_wake_notice' in context:
            delta_ctx['idle_wait_wake_notice'] = context['idle_wait_wake_notice']
        if controller._is_competition():
            delta_ctx = {k: delta_ctx[k] for k in ('delta_update', 'revision', 'previous_revision', 'phase', 'decision_path', 'director_notes_path', 'live_state_path', 'live_budget_path') if k in delta_ctx} | {k: delta_ctx[k] for k in ('active_tasks', 'changed_tasks', 'new_candidates', 'last_rejection', 'idle_wait_wake_notice', 'session_context_tokens', 'session_rotation_limit', 'handbook_consolidation_hint') if delta_ctx.get(k)} | ({'board_path': context['shared_board_path']} if context.get('shared_board_path') else {})
        prev_research_ids = set(prev_ds.get('seen_research_ids') or [])
        new_research_ids = [rid for rid in seen_research_ids if rid not in prev_research_ids]
        if context.get('research_archive_md') and (
            new_research_ids or research_count != int(prev_ds.get('research_count') or 0)
        ):
            delta_ctx['research_archive_md'] = context['research_archive_md']
            if new_research_ids:
                delta_ctx['new_research_ids'] = new_research_ids
        if controller.state['phase'] == 'closeout':
            delta_ctx['candidate_pool'] = context['candidate_pool']
        prompt = (
            '复用同一 Director 原生会话（增量事实更新；冻结 P/M 与既有历史已在会话上下文中，无需重复通读；'
            '按需读取已挂载的 BOARD.md / STATE.json / COST.json / MID_FEEDBACK.json；'
            '请持续通过 notes_delta 维护 DIRECTOR_NOTES.md 手册以备会话轮换无损交接）。'
            '基于以下最新反馈与余额，将当前 revision 的完整 DECISION JSON 写入 decision_path 并结构化返回。\n'
            + ((context.get('two_anchor_brief_md') or '').strip() + '\n' if context.get('two_anchor_brief_md') else '')
            + json.dumps(delta_ctx, ensure_ascii=False)
        )
        session_id = prev_ds['session']
        resume_flag = True
        baseline_compacts = int(prev_ds.get('compaction_count') or 0)
    else:
        if controller._is_competition():
            prompt = controller._render_competition_prompt(role_text, context)
        else:
            prompt = role_text + '\n' + json.dumps(context, ensure_ascii=False)
        session_id = str(uuid.uuid4())
        resume_flag = False
        baseline_compacts = 0

    entry = {
        'owner': owner,
        'status': 'starting',
        'session': session_id,
        'resume': resume_flag,
        'baseline_compacts': baseline_compacts,
        'director_invocation': number,
        'deadline_epoch': controller.config['budget']['deadline_epoch'],
        'feedback_revision': controller.state['revision'],
        'phase': controller.state['phase'],
        'started_epoch': time.time(),
        'archive_output': str(archive_dir / 'DECISION.json'),
        '_snapshot_meta': {
            'seen_candidate_ids': seen_cand_ids,
            'seen_research_ids': seen_research_ids,
            'task_sigs': task_sigs,
            'research_count': research_count,
            'model': next_model_name,
            'auth_mode': next_auth,
            'workspace': str(work),
        },
    }
    controller.state['director'] = entry
    controller.state['last_director_revision'] = controller.state['revision']
    fixture = None
    if controller.config['backend'] == 'simulation':
        fixture = controller.config['simulation']['decisions'][str(controller.state['revision'])]
    controller.start(owner, 'director', work, prompt, output, entry, fixture)


def queue_director_transport(controller, entry):
    if (controller.budget.exhausted() or entry['owner'] in controller.budget.denied_owners
            or time.time() >= entry['deadline_epoch']):
        return False
    evidence = Path(entry['evidence'])
    exit_path = evidence / 'EXIT.json'
    exit_doc = read_json(exit_path) if exit_path.exists() else {}
    session = native_session(evidence)
    nerr = exit_doc.get('native_error')
    nerr_msg = str(nerr.get('message') if isinstance(nerr, dict) else (nerr or '')).lower()
    unrouted_fresh = (
        not session
        or (
            not entry.get('resume')
            and not exit_doc.get('usage')
            and not exit_doc.get('response_models')
            and 'workspace routing discovery failed' in nerr_msg
        )
    )
    if unrouted_fresh:
        entry.update(
            status='pending',
            session=str(uuid.uuid4()),
            resume=False,
            transport_fresh_retry=True,
        )
    else:
        entry.update(
            status='pending',
            session=session,
            resume=True,
            transport_fresh_retry=False,
        )
    defer_transport_retry(entry)
    controller.save()
    controller.event('director.transport_retry', {
        'owner': entry['owner'],
        'evidence': entry['evidence'],
        'fresh_retry': bool(unrouted_fresh),
        'retry_at': entry['transport_retry_at'],
        'deadline_epoch': entry['deadline_epoch'],
    })
    return True


def resume_director(controller, entry, interruption):
    old = read_json(Path(entry['evidence']) / 'SPEC.json')
    instruction = {
        'provider_transport': '核对原会话的决定、产物及当前反馈后继续，沿用原截止与预算。',
        'structured_output_missing': '上次回传为空。核对已有决定，写入当前 revision 的完整 DECISION.json，再用简短 JSON 回传。沿用原截止和预算。',
    }.get(interruption, '核对已有决定和产物后继续，长输出拆段保存。原输出上限、截止和总预算不变。')
    fresh_retry = bool(entry.pop('transport_fresh_retry', False))
    entry.pop('transport_retry_at', None)
    if interruption != 'provider_transport':
        entry.pop('transport_retry_delay', None)
    if interruption == 'subscription_quota' or (interruption == 'provider_transport' and fresh_retry):
        prompt = old['prompt']
    else:
        prompt = json.dumps({'native_interruption': interruption, 'continuation_instruction': instruction,
                             'remaining_budget': controller.budget_context(), 'revision': controller.state['revision']},
                            ensure_ascii=False)
    controller.start(entry['owner'], 'director', old['workspace'], prompt, entry['output'], entry)


def director_review_due(controller, entry):
    if (controller.config['backend'] != 'native' or controller.state['phase'] != 'research' or
            any(e['status'] in ('pending','running','evaluating') for e in controller.state['tasks'].values())):
        entry.pop('idle_since_epoch',None)
        return False
    now=time.time()
    entry.setdefault('idle_since_epoch',now)
    return now-entry['idle_since_epoch'] >= controller.config.get('director_idle_turn_seconds',180)


def review_idle_director(controller, entry):
    """Bound an idle control turn, retaining its decision or native session."""
    owner=entry['owner'];evidence=Path(entry['evidence'])
    old=read_json(evidence/'SPEC.json')
    process=controller.processes.get(owner)
    stop_owned(entry,process)
    if process:process.wait(timeout=3)
    controller.event('director.idle_review',{'owner':owner,'evidence':str(evidence),
        'revision':controller.state['revision'],'deadline_epoch':controller.config['budget']['deadline_epoch']})
    output=Path(entry['output'])
    if output.is_file():
        try:
            decision=read_json(output)
            entry['status']='completed'
            controller.apply_decision(decision)
            return
        except (OSError,ValueError,KeyError,TypeError) as error:
            controller.event('director.idle_decision_rejected',{'owner':owner,'reason':str(error)})
    session=native_session(evidence)
    if session:
        entry.update(session=session,resume=True)
    else:
        entry.update(session=str(uuid.uuid4()),resume=False)
    entry['idle_since_epoch']=time.time()
    prompt=('' if session else old['prompt']+'\n')+json.dumps({'control_turn_review':
        '执行槽空闲。先提交可执行DECISION，或给出有依据的等待理由；需要较长调查时可派Executor。'
        '运行中目录未挂载给Director不表示任务消失；previous_return是前一轮结果，当前状态看execution的宿主事实。',
        'revision':controller.state['revision'],'live_state_path':str(controller.root/'live/STATE.json'),
        'remaining_budget':controller.budget_context()},ensure_ascii=False)
    controller.start(owner,'director',old['workspace'],prompt,entry['output'],entry)
