"""Prepare the read-only inputs, feedback, and prompt text for research turns."""

import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import time

from rsi_agent import director_help
from rsi_agent.bridge import process_identity, read_json
from rsi_agent.director_outcomes import TERMINAL


def task_feedback(controller, tid, entry):
    active = entry['status'] in ('pending', 'running', 'evaluating')
    previous = entry.get('return')
    pid = entry.get('pid')
    identity = entry.get('process_identity')
    process = controller.processes.get(entry.get('owner', tid))
    alive = bool(entry['status'] == 'running' and identity and pid and process_identity(pid) == identity and
                 (process is None or process.poll() is None))
    exec_info = {'source': 'SYSTEM_PROBE', 'native_invocation': entry.get('native_invocations', 0),
        'host_process_alive': alive if entry['status'] == 'running' else None,
        'workspace': entry['workspace'], 'workspace_exists_on_host': Path(entry['workspace']).is_dir(),
        'workspace_access': 'not_mounted_while_active' if active else 'readonly_on_next_director_turn',
        'recovery_in_progress': bool(active and previous and previous.get('native_interruption'))}
    if not active and entry.get('partial_files'):
        exec_info['partial_workspace_available'] = True
        exec_info['partial_files'] = list(entry['partial_files'][:8])
    return {'task': entry['task'], 'status': entry['status'],
        'return': None if active else previous,
        'previous_return': previous if active else None,
        'execution': exec_info}


def method_entries(controller):
    inputs = controller.root / 'inputs'
    return {name: {'path': str(path), 'version': controller.config['inputs'][version], 'content': path.read_text()}
            for name, path, version in [('P', inputs / 'p_path/SKILL.md', 'p_version'),
                                         ('M', inputs / 'm_path/INDEX.md', 'm_version')]}


def _strip_frontmatter(text):
    raw = str(text or '')
    if raw.startswith('---\n'):
        end = raw.find('\n---\n', 4)
        if end != -1:
            return raw[end + 5:].lstrip('\n')
    return raw


def _install_native_skills(controller, workspace):
    """Mount frozen P/M sub-skills into <workspace>/.agents/skills for native progressive disclosure."""
    if not controller._is_competition():
        return []
    installed = []
    dst_root = Path(workspace) / '.agents' / 'skills'
    for base in (controller.root / 'inputs/p_path/skills', controller.root / 'inputs/m_path/skills'):
        if not base.is_dir():
            continue
        for skill_dir in sorted(base.iterdir()):
            if not skill_dir.is_dir() or skill_dir.is_symlink() or not (skill_dir / 'SKILL.md').is_file():
                continue
            target = dst_root / skill_dir.name
            if not target.exists():
                dst_root.mkdir(parents=True, exist_ok=True)
                shutil.copytree(skill_dir, target, symlinks=False)
            installed.append(skill_dir.name)
    return installed


def _extract_numeric_eval_slices(res, primary_metric=None, *, limit=8):
    """Extract up to `limit` finite numeric slice metrics from evaluation.results (excluding primary & booleans)."""
    if not isinstance(res, dict):
        return {}
    skip = {primary_metric, 'valid', 'delivery_valid'}
    slices = {}
    for k, v in res.items():
        if k in skip or isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and math.isfinite(v):
            slices[k] = v
            if len(slices) >= limit:
                break
    return slices


def _clean_next_plan(val, *, max_len=300):
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ('none', 'null', 'n/a'):
        return None
    return s.replace('\n', ' ')[:max_len]


def _slim_competition_feedback(controller, feedback, candidate_pool=None):
    """Lossless feedback slimming: full active + compact latest 3 returned + 1-line index for ALL older terminal tasks."""
    if not isinstance(feedback, dict):
        return feedback, 0
    sel = controller.config.get('selection') or {}
    ev_cfg = controller.config.get('evaluation') or {}
    primary_metric = sel.get('metric') or ev_cfg.get('metric') or controller.config['task']['metrics'].get('primary', 'dev_score')

    # Build chronological return rank map: live returned_epoch > candidate return position > RETURN.json mtime > dispatch order.
    cand_return_pos = {}
    pool_src = candidate_pool if isinstance(candidate_pool, list) else controller.state.get('candidates', [])
    for pos, row in enumerate(pool_src):
        if isinstance(row, dict) and row.get('task_id'):
            cand_return_pos[row['task_id']] = pos
    tasks_state = controller.state.get('tasks', {})

    def _terminal_recency_key(item):
        orig_idx, tid, view = item
        t_entry = tasks_state.get(tid) if isinstance(tasks_state, dict) else None
        ret_ep = None
        if isinstance(t_entry, dict) and type(t_entry.get('returned_epoch')) in (int, float):
            ret_ep = float(t_entry['returned_epoch'])
        cand_pos = cand_return_pos.get(tid, -1)
        ret_mtime = 0.0
        if ret_ep is None and cand_pos < 0:
            ret_file = controller.root / 'tasks' / str(tid) / 'RETURN.json'
            try:
                if ret_file.is_file():
                    ret_mtime = float(ret_file.stat().st_mtime)
            except OSError:
                pass
        return (
            1 if ret_ep is not None else 0,
            ret_ep if ret_ep is not None else 0.0,
            cand_pos,
            ret_mtime,
            orig_idx,
        )

    active_items = []
    terminal_items = []
    for idx, (tid, view) in enumerate(feedback.items()):
        if not isinstance(view, dict):
            continue
        st = view.get('status')
        if st in TERMINAL:
            terminal_items.append((idx, tid, view))
        else:
            active_items.append((tid, view))
    terminal_items.sort(key=_terminal_recency_key)
    recent_tids = {tid for _, tid, _ in terminal_items[-3:]}
    help_ctx = controller.director_help_context() if hasattr(controller, 'director_help_context') else None
    pending_resume_tids = {
        str(item.get('task_id') or '')
        for item in ((help_ctx or {}).get('resolved_pending_resume') or [])
        if item.get('task_id')
    }
    recent_tids |= pending_resume_tids

    def _compact_view(view, *, is_terminal):
        out = {'status': view.get('status')}
        task = view.get('task')
        if isinstance(task, dict):
            t_slim = {
                k: task[k] for k in ('id', 'line_id', 'executor_tier', 'family', 'deanchor', 'startpoint')
                if task.get(k) not in (None, '', [], {})
            }
            if not is_terminal and task.get('question'):
                t_slim['question'] = str(task['question'])[:200]
            if not is_terminal and task.get('budget'):
                t_slim['budget'] = task['budget']
            out['task'] = t_slim
        ex = view.get('execution')
        if isinstance(ex, dict):
            ex_slim = {k: ex[k] for k in ('workspace', 'native_invocations', 'elapsed_seconds', 'partial_workspace_available', 'partial_files') if ex.get(k) not in (None, [])}
            if ex_slim:
                out['execution'] = ex_slim
        ret = view.get('return')
        if isinstance(ret, dict):
            ev = ret.get('evaluation') or {}
            res = ev.get('results') if isinstance(ev, dict) else None
            cand = ret.get('candidate') if isinstance(ret.get('candidate'), dict) else None
            dv = ret.get('delivery_validation') if isinstance(ret.get('delivery_validation'), dict) else None
            r_slim = {'status': ret.get('status')}
            is_blocked_ret = ret.get('status') == 'blocked'
            if ret.get('conclusion'):
                r_slim['conclusion'] = (
                    director_help.redact_credentials(ret['conclusion'], max_len=240)
                    if is_blocked_ret else str(ret['conclusion'])[:240]
                )
            if ret.get('reason'):
                r_slim['reason'] = (
                    director_help.redact_credentials(ret['reason'], max_len=160)
                    if is_blocked_ret else str(ret['reason'])[:160]
                )
            np_src = director_help.redact_credentials(ret.get('next_plan')) if (is_blocked_ret and ret.get('next_plan')) else ret.get('next_plan')
            np_txt = _clean_next_plan(np_src, max_len=300)
            if np_txt:
                r_slim['next_plan'] = np_txt
            if ret.get('native_interruption'):
                r_slim['native_interruption'] = ret['native_interruption']
            if ret.get('outcome_group') and ret.get('status') != 'completed':
                r_slim['outcome_group'] = ret['outcome_group']
            if isinstance(res, dict):
                compact_res = {}
                if primary_metric and primary_metric in res:
                    compact_res[primary_metric] = res[primary_metric]
                if 'valid' in res:
                    compact_res['valid'] = res['valid']
                slices = _extract_numeric_eval_slices(res, primary_metric, limit=8)
                compact_res.update(slices)
                if compact_res:
                    r_slim['evaluation_results'] = compact_res
            if cand:
                r_slim['candidate'] = {k: cand[k] for k in ('path', 'delivery_path') if cand.get(k)}
            if dv and dv.get('valid') is not None:
                r_slim['delivery_valid'] = dv['valid']
            out['return'] = r_slim
        return out

    def _one_line_terminal(view):
        st = view.get('status')
        row = {'status': st}
        task = view.get('task') if isinstance(view.get('task'), dict) else {}
        if task.get('line_id'):
            row['line_id'] = task['line_id']
        ret = view.get('return') if isinstance(view.get('return'), dict) else {}
        if st != 'completed' and ret.get('outcome_group'):
            row['outcome_group'] = ret['outcome_group']
        res = ((ret.get('evaluation') or {}).get('results'))
        if isinstance(res, dict) and primary_metric in res and type(res[primary_metric]) in (int, float) and math.isfinite(res[primary_metric]):
            row['score'] = res[primary_metric]
        # Preserve failure/block reason verbatim (redacted for blocked) so Director never re-dispatches dead ends.
        raw_note = (ret.get('reason') or ret.get('conclusion')) if st != 'completed' else (ret.get('conclusion') or ret.get('reason'))
        if raw_note:
            cap = 160 if st != 'completed' else 100
            if st == 'blocked':
                row['summary'] = director_help.redact_credentials(raw_note, max_len=cap)
            else:
                row['summary'] = str(raw_note).replace('\n', ' ')[:cap]
        ex = view.get('execution') if isinstance(view.get('execution'), dict) else {}
        if ex.get('partial_files'):
            row['partial_files'] = list(ex['partial_files'][:6])
        return row

    slim_fb = {}
    for tid, view in active_items:
        slim_fb[tid] = _compact_view(view, is_terminal=False)
    can_redispatch_help = bool((help_ctx or {}).get('can_redispatch', True))
    for _, tid, view in terminal_items:
        if tid in recent_tids:
            slim_row = _compact_view(view, is_terminal=True)
            if tid in pending_resume_tids:
                slim_row['help_request_status'] = 'resolved_pending_resume' if can_redispatch_help else 'resolved'
            slim_fb[tid] = slim_row
        else:
            slim_fb[tid] = _one_line_terminal(view)
    return slim_fb, 0


def _slim_competition_candidate_pool(controller, pool, phase='research'):
    """Lossless candidate_pool slimming: 1-line index for EVERY candidate + rich slices/next_plan on featured rows."""
    if not isinstance(pool, list):
        return pool, 0
    sel = controller.config.get('selection') or {}
    ev_cfg = controller.config.get('evaluation') or {}
    metric = sel.get('metric') or ev_cfg.get('metric') or controller.config['task']['metrics'].get('primary', 'dev_score')
    mode = sel.get('mode') or ev_cfg.get('mode') or controller.config['task']['metrics'].get('direction', 'max')
    sign = 1.0 if mode == 'max' else -1.0

    def _dev_val(item):
        res = ((item.get('evaluation') or {}).get('results'))
        if isinstance(res, dict) and res.get('valid') is not False:
            val = res.get(metric)
            if type(val) in (int, float) and math.isfinite(val):
                return float(val)
        return None

    indexed = list(enumerate(pool))
    dev_ranked = [
        (sign * dv, idx) for idx, it in indexed
        if isinstance(it, dict) for dv in (_dev_val(it),) if dv is not None
    ]
    dev_ranked.sort(key=lambda x: (-x[0], x[1]))

    featured_indices = set()
    # Always feature t0-baseline, any MID-scored/unretrievable-LB candidate, and overall_best.
    for idx, it in indexed:
        if not isinstance(it, dict):
            continue
        di = it.get('delivery_identity') if isinstance(it.get('delivery_identity'), dict) else {}
        roles = it.get('archive_roles') or []
        if (it.get('id') == 't0-baseline'
                or it.get('public_score') is not None
                or di.get('unretrievable_public_score') is not None
                or 'overall_best' in roles):
            featured_indices.add(idx)

    if phase == 'closeout':
        valid_ranked = [
            idx for _, idx in dev_ranked
            if ((pool[idx].get('delivery_validation') or {}).get('valid') is not False)
        ]
        for idx in valid_ranked[:12]:
            featured_indices.add(idx)
        if not featured_indices:
            featured_indices = set(range(min(len(pool), 12)))
    else:
        for _, idx in dev_ranked[:5]:
            featured_indices.add(idx)
        for idx, _ in indexed[-3:]:
            featured_indices.add(idx)

    slim_items = []
    for idx, it in indexed:
        if not isinstance(it, dict):
            continue
        cand = it.get('candidate') if isinstance(it.get('candidate'), dict) else {}
        dv = it.get('delivery_validation') if isinstance(it.get('delivery_validation'), dict) else {}
        res = ((it.get('evaluation') or {}).get('results'))
        dev_val = _dev_val(it)
        eval_slices = _extract_numeric_eval_slices(res, metric, limit=8)

        if idx in featured_indices:
            cand_slim = {}
            if cand.get('path'):
                cand_slim['path'] = cand['path']
            if cand.get('delivery_path') and cand.get('delivery_path') != cand.get('path'):
                cand_slim['delivery_path'] = cand['delivery_path']
            row = {
                'id': it.get('id'),
                'task_id': it.get('task_id'),
                'dev_score': dev_val,
                'public_score': it.get('public_score'),
                'delivery_valid': dv.get('valid'),
                'candidate': cand_slim,
            }
            for opt_k in ('workspace', 'family', 'parent_id', 'children_count', 'deanchored', 'delivery_identity'):
                if it.get(opt_k) not in (None, '', [], {}):
                    row[opt_k] = it[opt_k]
            inh = it.get('inheritable_files')
            if phase != 'closeout' and isinstance(inh, list) and inh:
                row['inheritable_files'] = inh[:8]
            if eval_slices:
                row['eval_slices'] = eval_slices
            if it.get('conclusion'):
                row['conclusion'] = str(it['conclusion']).replace('\n', ' ')[:240]
            if phase != 'closeout':
                np_txt = _clean_next_plan(it.get('next_plan'), max_len=300)
                if np_txt:
                    row['next_plan'] = np_txt
        else:
            # Non-featured candidate: keep a compact 1-line index so EVERY stepping stone remains visible.
            row = {
                'id': it.get('id'),
                'task_id': it.get('task_id'),
            }
            if it.get('family'):
                row['family'] = it['family']
            if dev_val is not None:
                row['dev_score'] = dev_val
            if it.get('public_score') is not None:
                row['public_score'] = it['public_score']
            if dv.get('valid') is not None:
                row['delivery_valid'] = dv['valid']
            if it.get('deanchored') is not None:
                row['deanchored'] = it['deanchored']
        slim_items.append(row)
    return slim_items, 0


def _collect_prior_findings_docs(controller, *, deanchor=False):
    """Deterministically gather PRIOR_FINDINGS*, DISCUSSIONS_BRIEF*, and RESIDUAL_DIAGNOSIS*.md for cacheable prefix."""
    prefixes = ('PRIOR_FINDINGS', 'DISCUSSIONS_BRIEF', 'RESIDUAL_DIAGNOSIS')
    roots = [controller.root / 'inputs', controller.root / 'inputs/m_path']
    if not deanchor:
        roots.append(controller.root / 'inputs/startpoint')
    for item in controller.config.get('native', {}).get('readonly_paths', []) or []:
        if deanchor and isinstance(item, dict) and item.get('anchor'):
            continue
        raw = (item.get('source') or item.get('path')) if isinstance(item, dict) else item
        if raw:
            roots.append(Path(raw))
    found = []
    seen = set()
    for src in roots:
        try:
            if src.is_file() and src.name.upper().startswith(prefixes) and src.suffix.lower() == '.md':
                res = src.resolve()
                if res not in seen:
                    seen.add(res)
                    found.append(src)
            elif src.is_dir():
                for p in sorted(src.glob('*.md'), key=lambda x: x.name):
                    if p.is_file() and p.name.upper().startswith(prefixes):
                        res = p.resolve()
                        if res not in seen:
                            seen.add(res)
                            found.append(p)
        except OSError:
            continue
    found.sort(key=lambda p: (p.name, str(p)))
    docs = []
    seen_content = set()
    for p in found:
        try:
            text = p.read_text(encoding='utf-8')
        except OSError:
            continue
        if text.strip():
            sig = (p.name, hashlib.sha256(text.encode('utf-8')).hexdigest())
            if sig in seen_content:
                continue
            seen_content.add(sig)
            docs.append({'name': p.name, 'path': str(p), 'content': text})
    return docs


def _orientation_path(controller):
    return controller.root / 'live' / 'orientation' / 'ORIENTATION.md'


def _ensure_orientation_skeleton(controller):
    """Generate Host-maintained live/ORIENTATION.md skeleton once (idempotent)."""
    orient_p = _orientation_path(controller)
    mirror_p = controller.root / 'live' / 'ORIENTATION.md'
    if orient_p.is_file():
        if not mirror_p.is_file():
            try:
                mirror_p.write_text(orient_p.read_text(encoding='utf-8'), encoding='utf-8')
            except OSError:
                pass
        return orient_p
    orient_p.parent.mkdir(parents=True, exist_ok=True)
    task_cfg = controller.config.get('task') or {}
    metrics = task_cfg.get('metrics') or {}
    native = controller.config.get('native') or {}
    mcp_cfg = controller.config.get('mcp') or {}
    binding = mcp_cfg.get('binding') if isinstance(mcp_cfg.get('binding'), dict) else {}
    caps = list(mcp_cfg.get('tool_capabilities') or [])
    mid_cfg = controller.config.get('mid_submissions') if isinstance(controller.config.get('mid_submissions'), dict) else {}
    sp_dir = controller.root / 'inputs/startpoint'
    sp_files = []
    if sp_dir.is_dir():
        try:
            sp_files = sorted(p.name for p in sp_dir.iterdir() if not p.name.startswith('.'))[:12]
        except OSError:
            sp_files = []
    data_hint = str(native.get('data_path') or 'workspace/data (if mounted)')
    sub_name = (
        mid_cfg.get('submission_filename')
        or binding.get('submission_filename')
        or ('kernel-metadata.json + offline bundle' if controller._is_kernels_only_competition() else 'submission.csv')
    )
    lines = [
        '# Environment & Task Orientation (ORIENTATION.md)',
        '',
        '## Host Facts',
        f"- **Primary Metric**: `{metrics.get('primary', 'score')}` (`direction={metrics.get('direction', 'max')}`)",
        f"- **Data Path**: `{data_hint}`",
        f"- **Startpoint Entries**: {', '.join(f'`{n}`' for n in sp_files) if sp_files else '(none)'}",
        f"- **Delivery Contract**: `{'Type C (kernels-only offline bundle)' if controller._is_kernels_only_competition() else 'Direct submission'}` | expected target: `{sub_name}` | `delivery_validation={bool(controller.config.get('delivery_validation'))}`",
        f"- **Bound Tools**: {', '.join(caps) if caps else '(local workspace tools)'}",
    ]
    if binding.get('gpu_host') or binding.get('gpu_mib'):
        lines.append(f"- **GPU Pool**: host=`{binding.get('gpu_host') or 'dynamic'}`, gpu_mib=`{binding.get('gpu_mib', 0)}` (pass `wait_seconds=300..900` on `gpu_control(action=status)`)")
    lines += [
        f"- **Shared Research Archive**: `{controller._research_store_dir()}` (read-only)",
        '',
        '## Executor-Reported Environment Facts (Append-Only)',
        '',
    ]
    content = '\n'.join(lines)
    orient_p.write_text(content, encoding='utf-8')
    mirror_p.write_text(content, encoding='utf-8')
    return orient_p


def _append_orientation_env_facts(controller, tid, env_facts):
    """Deduplicate and append verified Executor env_facts to ORIENTATION.md (capped at 2 KB)."""
    if not isinstance(env_facts, list) or not env_facts:
        return
    orient_p = controller._ensure_orientation_skeleton()
    mirror_p = controller.root / 'live' / 'ORIENTATION.md'
    max_bytes = 2048
    try:
        current_text = orient_p.read_text(encoding='utf-8')
    except OSError:
        return
    cur_bytes = len(current_text.encode('utf-8'))
    recorded = controller.state.setdefault('orientation_env_facts', [])
    seen_norm = {re.sub(r'\s+', ' ', str(x).strip().lower()) for x in recorded if str(x).strip()}
    new_lines = []
    for raw in env_facts:
        if not isinstance(raw, str):
            continue
        clean = re.sub(r'\s+', ' ', raw.strip())[:160]
        if not clean:
            continue
        norm = clean.lower()
        if norm in seen_norm or norm in current_text.lower():
            continue
        line = f'- [{tid}] {clean}\n'
        line_bytes = len(line.encode('utf-8'))
        if cur_bytes + line_bytes > max_bytes:
            break
        seen_norm.add(norm)
        recorded.append(clean)
        new_lines.append(line)
        cur_bytes += line_bytes
    if not new_lines:
        return
    updated = current_text + ''.join(new_lines)
    orient_p.write_text(updated, encoding='utf-8')
    mirror_p.write_text(updated, encoding='utf-8')


def _director_notes_markdown(controller):
    """Render recent DIRECTOR_NOTES plus all open hypotheses without losing append-only IDs."""
    notes = controller.state.get('director_notes') or []
    if not notes:
        return ''
    recent = notes[-12:]
    recent_ids = {n.get('id') for n in recent}
    open_hyps = [n for n in notes if n.get('kind') == 'hypothesis' and n.get('id') not in recent_ids]
    selected = open_hyps + recent
    lines = [f'完整只增日志：`{controller.root / "live/DIRECTOR_NOTES.md"}`（共 {len(notes)} 条）。']
    for n in selected:
        refs = ', '.join(str(r) for r in (n.get('refs') or [])[:6])
        ref_tail = f' | refs: {refs}' if refs else ''
        lines.append(f"- [{n.get('id')}] ({n.get('kind')} | rev={n.get('revision')}) {n.get('text')}{ref_tail}")
    return '\n'.join(lines)


def _record_director_notes_delta(controller, decision):
    """Validate and append Director notes_delta entries to live/DIRECTOR_NOTES.md (append-only)."""
    delta = decision.get('notes_delta')
    if delta is None:
        return
    if not isinstance(delta, list):
        raise ValueError('notes_delta must be a list of note objects or null')
    allowed_kinds = {'searched', 'finding', 'hypothesis', 'regime_dead_end'}
    validated = []
    for item in delta:
        if not isinstance(item, dict):
            raise ValueError('Each notes_delta item must be an object with kind, text, refs')
        kind = item.get('kind')
        text = item.get('text')
        refs = item.get('refs') if item.get('refs') is not None else []
        if kind not in allowed_kinds:
            raise ValueError(f'Invalid notes_delta.kind: {kind!r}')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('notes_delta.text must be a non-empty string')
        if not isinstance(refs, list) or any(not isinstance(r, str) for r in refs):
            raise ValueError('notes_delta.refs must be a list of strings')
        validated.append({
            'kind': kind,
            'text': re.sub(r'\s+', ' ', text.strip())[:300],
            'refs': [r.strip()[:120] for r in refs if r.strip()][:8],
        })
    if not validated:
        return
    notes = controller.state.setdefault('director_notes', [])
    live_dir = controller.root / 'live'
    live_dir.mkdir(parents=True, exist_ok=True)
    notes_path = live_dir / 'DIRECTOR_NOTES.md'
    if not notes_path.exists():
        notes_path.write_text('# Director Notes (Append-Only)\n\n', encoding='utf-8')
    append_lines = []
    for row in validated:
        nid = f'N{len(notes) + 1}'
        rec = {
            'id': nid,
            'decision_id': decision['id'],
            'revision': controller.state['revision'],
            'kind': row['kind'],
            'text': row['text'],
            'refs': row['refs'],
            'epoch': time.time(),
        }
        notes.append(rec)
        ref_tail = f" | refs: {', '.join(row['refs'])}" if row['refs'] else ''
        append_lines.append(
            f"- [{nid}] ({row['kind']} | rev={rec['revision']} | {decision['id']}) {row['text']}{ref_tail}\n"
        )
    with notes_path.open('a', encoding='utf-8') as stream:
        stream.writelines(append_lines)


def _render_competition_static_prefix(controller, role_text, context):
    """Build the byte-identical cacheable static prefix (role + full GOAL + P + M + PRIOR_FINDINGS)."""
    goal_md = context.get('goal_md')
    entries = context.get('frozen_method_entries')
    p_entry = entries.get('P') if isinstance(entries, dict) else None
    m_entry = entries.get('M') if isinstance(entries, dict) else None
    prior_docs = context.get('prior_findings_docs') or []
    sections = [role_text.strip()]
    if goal_md and str(goal_md).strip():
        sections.append('## 本场目标 (GOAL)\n\n' + str(goal_md).strip())
    if isinstance(p_entry, dict) and str(p_entry.get('content') or '').strip():
        p_ver = p_entry.get('version') or 'P'
        sections.append(f'## 研究方法 (P: {p_ver})\n\n' + _strip_frontmatter(p_entry['content']).strip())
    if isinstance(m_entry, dict) and str(m_entry.get('content') or '').strip():
        m_ver = m_entry.get('version') or 'M'
        sections.append(f'## 跨赛经验索引 (M: {m_ver})\n\n' + _strip_frontmatter(m_entry['content']).strip())
    for doc in prior_docs:
        if isinstance(doc, dict) and str(doc.get('content') or '').strip():
            sections.append(f"## 历史发现 ({doc.get('name', 'PRIOR_FINDINGS.md')})\n\n" + str(doc['content']).strip())
    return '\n\n'.join(sections)


def _render_competition_prompt(controller, role_text, context):
    """Render competition prompts as a strictly cacheable static prefix plus dynamic Markdown + slim JSON suffix."""
    static_prefix = _render_competition_static_prefix(controller, role_text, context)
    slim = dict(context)
    slim.pop('goal_md', None)
    slim.pop('prior_findings_docs', None)
    research_md = slim.pop('research_archive_md', None)
    linked_research_md = slim.pop('linked_research_briefs_md', None)
    notes_md = slim.pop('director_notes_md', None)
    orientation_md = slim.pop('orientation_md', None)
    handoff_md = slim.pop('handoff_cards_md', None)
    board_tail = slim.pop('shared_board_tail', None)
    brief_md = slim.pop('two_anchor_brief_md', None)
    entries = slim.get('frozen_method_entries')
    if isinstance(entries, dict):
        slim['frozen_method_entries'] = {
            k: {mk: mv for mk, mv in v.items() if mk != 'content'}
            for k, v in entries.items()
            if isinstance(v, dict)
        }
    raw_pool = slim.get('candidate_pool')
    if isinstance(slim.get('feedback'), dict):
        slim_fb, fb_omitted = _slim_competition_feedback(controller, slim['feedback'], candidate_pool=raw_pool)
        slim['feedback'] = slim_fb
        if fb_omitted:
            slim['feedback_omitted_terminal_count'] = fb_omitted
    if isinstance(raw_pool, list):
        slim_pool, pool_omitted = _slim_competition_candidate_pool(
            controller,
            raw_pool, phase=str(slim.get('phase') or 'research'),
        )
        slim['candidate_pool'] = slim_pool
        if pool_omitted:
            slim['candidate_pool_omitted_count'] = pool_omitted
    if isinstance(slim.get('previous_decisions'), dict) and len(slim['previous_decisions']) > 6:
        dec_items = list(slim['previous_decisions'].items())
        slim['previous_decisions'] = dict(dec_items[-6:])
        slim['previous_decisions_omitted_count'] = len(dec_items) - 6
    dynamic_sections = []
    if orientation_md and str(orientation_md).strip():
        dynamic_sections.append('## 环境与任务速查 (ORIENTATION.md)\n\n' + str(orientation_md).strip())
    if handoff_md and str(handoff_md).strip():
        dynamic_sections.append('## 上游交接卡片 (HANDOFF.md)\n\n' + str(handoff_md).strip())
    if research_md and str(research_md).strip():
        dynamic_sections.append('## 研究档案索引 (live/research)\n\n' + str(research_md).strip())
    if linked_research_md and str(linked_research_md).strip():
        dynamic_sections.append('## 关联深度调研正文 (Linked Deep Research)\n\n' + str(linked_research_md).strip())
    if notes_md and str(notes_md).strip():
        dynamic_sections.append('## Director 外部记忆 (DIRECTOR_NOTES.md)\n\n' + str(notes_md).strip())
    if board_tail and str(board_tail).strip():
        dynamic_sections.append('## 共享进展板摘要 (BOARD.md)\n\n' + str(board_tail).strip())
    help_md = director_help.render_help_markdown(slim.get('help_requests'))
    if help_md:
        dynamic_sections.append('## 求助通道与待续任务 (Help Requests)\n\n' + help_md)
    if brief_md and str(brief_md).strip():
        dynamic_sections.append(str(brief_md).strip())
    dynamic_sections.append('## 运行态上下文 (JSON)\n\n```json\n' + json.dumps(slim, ensure_ascii=False) + '\n```')
    return static_prefix + '\n\n' + '\n\n'.join(dynamic_sections) + '\n'


def research_progress(controller,tid=None):
    """Verified score arithmetic and current original-budget fractions."""
    path=controller.root/'inputs/STARTPOINT.json';manifest=read_json(path) if path.exists() else {}
    settings=controller.config.get('evaluation',manifest.get('evaluation',{}));metric=settings.get('metric')
    mode=settings.get('mode',controller.config['task']['metrics'].get('direction','max'));sign=1 if mode=='max' else -1
    records=[r for r in controller.state.get('candidates',[]) if tid is None or r['task_id']==tid]
    measured=[]
    for row in records:
        path=row['return'].get('host_evaluation')
        if path and Path(path).is_file():
            receipt=read_json(path)
            if receipt.get('valid') is True and (not metric or receipt['metric']==metric):
                measured.append((receipt['value'],path,row['task_id']))
    best=max(measured,key=lambda row:sign*row[0]) if measured else None
    start=manifest.get('selected',{}).get('evaluation',{}).get('value')
    frontiers=[]
    for kind,reference in manifest.get('frontiers',{}).items():
        if not isinstance(reference,dict):continue
        value=reference.get('value')
        same_family=(settings.get('metric_family') is not None and
                     settings['metric_family']==reference.get('metric_family'))
        if (type(value) in (int,float) and math.isfinite(value) and reference.get('verified') is True and
                (not metric or reference.get('metric',metric)==metric or same_family)):
            frontiers.append({'kind':kind,**reference})
    known=max(frontiers,key=lambda ref:sign*ref['value']) if frontiers else None
    limits=controller.config['budget'];requests=controller.budget.data['requests']
    if tid is not None and controller.config['condition']=='I':
        request_limit=controller.state['tasks'][tid]['task']['budget'].get('model_requests')
        used=sum(r['owner']==tid for r in requests);scope='own_independent_allocation'
    else:request_limit=limits.get('model_requests');used=controller.budget.data['model_requests'];scope='whole_condition'
    declared=[t['budget']['seconds'] for t in controller.config.get('independent_tasks',[])]
    total_seconds=limits.get('time_limit_seconds') or max(declared or [limits['deadline_epoch']-controller.config['started_epoch']])
    seconds=max(0,controller.research_deadline()-time.time());left=max(0,request_limit-used) if request_limit is not None else None
    return {'measured_gain_from_startpoint':sign*(best[0]-start) if best and start is not None else None,
        'best_saved_value':best[0] if best else None,'host_receipt':best[1] if best else None,
        'gap_to_known_best':sign*(known['value']-best[0]) if best and known else None,
        'known_best_reference':known,
        'comparison_note':'Gap is descriptive when a platform/page score and local estimator use different protocols; it is not a controlled performance estimate.',
        'remaining_research_seconds':seconds,'remaining_time_fraction':min(1,seconds/total_seconds) if total_seconds>0 else None,
        'remaining_model_requests':left,'remaining_request_fraction':left/request_limit if request_limit is not None else None,
        'request_limit_enforced':request_limit is not None,'request_scope':scope}


def compact_return(controller, value):
    if not value:return None
    evaluation=value.get('evaluation') or {}
    results=evaluation.get('results') or {}
    config=evaluation.get('config') or {}
    delivery=value.get('delivery_validation') or {}
    is_blocked = value.get('status') == 'blocked'
    reason_val = director_help.redact_credentials(value.get('reason', ''), max_len=400) if is_blocked else str(value.get('reason',''))[:400]
    conc_val = director_help.redact_credentials(value.get('conclusion', ''), max_len=900) if is_blocked else str(value.get('conclusion',''))[:900]
    nplan_val = director_help.redact_credentials(value.get('next_plan', ''), max_len=600) if is_blocked else str(value.get('next_plan',''))[:600]
    return {'status':value.get('status'),'reason':reason_val,
        'conclusion':conc_val,
        'native_interruption':value.get('native_interruption'),
        'candidate':value.get('candidate'),'host_evaluation':value.get('host_evaluation'),
        'evaluation':{'config':{k:config[k] for k in ('metric','mode','receipt') if k in config},
            'results':{k:v for k,v in results.items() if v is None or type(v) in (int,float,bool) or isinstance(v,str) and len(v)<160}},
        'delivery_validation':{'valid':delivery.get('valid'),'reason':str(delivery.get('reason',''))[:300]},
        'next_plan':nplan_val,
        'summary_scope':'Prompt projection only; full return remains in live state and original task records.'}


def budget_context(controller):
    limits = controller.config['budget']
    reserve = controller.config.get('closeout', {})
    research_deadline = controller.research_deadline()
    def remaining(key, reserve_amount=0):
        return max(0, limits[key] - reserve_amount - controller.budget.data[key]) if limits.get(key) is not None else None
    total=limits.get('gpu_seconds',0)
    ledger=controller.root/'control/GPU_BUDGET.json'
    jobs=list(read_json(ledger).get('jobs',{}).values()) if ledger.exists() else []
    charged=sum(j.get('charged_seconds',0) for j in jobs)
    reserved=sum(j.get('reserved_seconds',0) for j in jobs)
    return {'limits': limits, 'spent': {k: controller.budget.data[k] for k in
        ('model_requests', 'request_bytes', 'input_tokens', 'output_tokens', 'cost_usd')},
        'remaining': {'model_requests': remaining('model_requests'),
                      'request_bytes': remaining('request_bytes'),
                      'seconds': max(0, limits['deadline_epoch'] - time.time())},
        'api_dollars':controller.budget.api_dollars(),
        'gpu_job_wall':{'limit_seconds':total,'charged_seconds':charged,'reserved_seconds':reserved,
            'group_remaining_seconds':max(0,total-charged-reserved),
            'director_direct_job_limit_seconds':0,
            'scope':'Shared group GPU job wall time; Director may dispatch Executor allocations even though its direct-job limit is zero'},
        'phase': controller.state['phase'], 'closeout': controller.config.get('closeout', {}),
        'research_remaining': {
            'model_requests': remaining('model_requests',reserve.get('model_requests',0)) if controller.state['phase'] == 'research' else 0,
            'seconds': max(0, research_deadline - time.time()) if controller.state['phase'] == 'research' else 0},
        'research_deadline_epoch': research_deadline,
        'source': str(controller.root / 'live/COST.json')}
