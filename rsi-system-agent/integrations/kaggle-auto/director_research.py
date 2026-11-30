"""Research requests, reports, and the asynchronous research process."""

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

from rsi_agent.bridge import read_json


def _research_store_dir(controller):
    return controller.root / 'live' / 'research'


def _has_fresh_deep_research_ref(controller, decision):
    prior_refs = {
        str(ref)
        for d in controller.state.get('decisions', {}).values()
        if d.get('action') == 'dispatch'
        for ref in (d.get('evidence_refs') or [])
    }
    for ref in (decision.get('evidence_refs') or []):
        sref = str(ref)
        if 'deep-research-' in sref and sref not in prior_refs:
            try:
                if Path(sref).is_file():
                    return True
            except OSError:
                pass
    return False


def _validate_dual_island_dispatch(controller, decision):
    """Non-blocking plateau advisory check: records research_explore without forcing blind deanchor."""
    health = controller._exploration_health()
    if not health['dual_island_gate_active']:
        return False
    return _has_fresh_deep_research_ref(controller, decision)


def _collect_handoff_cards(controller, entry):
    """Collect <=2KB HANDOFF.md cards from continued/inspired/required upstream roots. NEVER when deanchor=True."""
    if entry.get('deanchor') or (entry.get('task') or {}).get('deanchor'):
        return [], ''
    candidates = []
    seen_paths = set()

    def _add_root(label, root_path):
        if not root_path:
            return
        p = Path(root_path) / 'HANDOFF.md'
        if not p.is_file():
            return
        try:
            res = p.resolve()
        except OSError:
            return
        if res in seen_paths:
            return
        try:
            raw = p.read_bytes()
        except OSError:
            return
        text = raw[:2048].decode('utf-8', errors='replace').strip()
        if not text:
            return
        seen_paths.add(res)
        candidates.append({'label': label, 'path': str(p), 'content': text})

    if entry.get('workspace_copy') and entry.get('source'):
        _add_root('continued_workspace', entry['source'])
    by_id = {r.get('id'): r for r in controller._all_candidate_records() if r.get('id')}
    for cid in (entry.get('inspiration_ids') or []):
        rec = by_id.get(cid)
        if not rec:
            continue
        t_entry = controller.state.get('tasks', {}).get(rec['task_id'])
        if t_entry and t_entry.get('workspace'):
            _add_root(f'inspiration:{cid}', t_entry['workspace'])
        cand = (rec.get('return') or {}).get('candidate')
        if isinstance(cand, dict) and cand.get('path'):
            _add_root(f'inspiration:{cid}', Path(cand['path']).parent)
    for dep in (entry.get('resolved_dependencies') or []):
        if isinstance(dep, dict) and dep.get('mount_root'):
            _add_root(f"dependency:{dep.get('candidate_id', '-')}", dep['mount_root'])
    cards = candidates[:3]
    if not cards:
        return [], ''
    parts = []
    for c in cards:
        parts.append(f"### {c['label']} (`{c['path']}`)\n\n{c['content']}")
    return cards, '\n\n'.join(parts)


def _research_context_hint(controller):
    """Derive a concise competition/problem domain anchor for deep_research query disambiguation."""
    parts = []
    mid = controller.config.get('mid_submissions')
    comp = str((mid.get('competition') if isinstance(mid, dict) else '') or '').strip()
    if comp:
        parts.append(f'competition={comp}')
    task_name = str((controller.config.get('task') or {}).get('name') or '').strip()
    if task_name and task_name.lower() != comp.lower():
        parts.append(task_name)
    goal_file = controller.root / 'inputs/GOAL.md'
    if goal_file.is_file():
        try:
            for raw in goal_file.read_text(encoding='utf-8', errors='replace').splitlines():
                line = re.sub(r'^[#>\-\*\s]+', '', raw).strip()
                if line:
                    parts.append(line)
                    if len(' | '.join(parts)) >= 180:
                        break
        except OSError:
            pass
    return re.sub(r'\s+', ' ', ' | '.join(parts)).strip()[:240]


def _collect_linked_research_briefs(controller, entry, max_reports=2, max_chars_each=2600):
    """Return compact synthesized bodies (without raw appendix) for dr-* reports linked to this task."""
    refs = [str(r).strip() for r in (entry.get('research_refs') or []) if str(r).strip()]
    if not refs:
        return ''
    store = controller._research_store_dir()
    if not store.is_dir():
        return ''
    from rsi_agent.host_tools.deep_research import extract_synthesis_body
    blocks = []
    seen = set()
    for rid in refs:
        if rid in seen or len(blocks) >= max_reports:
            continue
        seen.add(rid)
        p = store / f'{rid}.md'
        if not p.is_file():
            continue
        try:
            body = extract_synthesis_body(p.read_text(encoding='utf-8', errors='replace'), max_chars=max_chars_each)
        except OSError:
            continue
        if body:
            blocks.append(f'### [{rid}] (`{p}`)\n\n{body}')
    return '\n\n---\n\n'.join(blocks)


def _research_archive_summary(controller):
    """Read live/research/INDEX.json plus any running async research jobs."""
    store = controller._research_store_dir()
    idx_path = store / 'INDEX.json'
    items = []
    if idx_path.is_file():
        try:
            data = read_json(idx_path)
            if isinstance(data, dict) and isinstance(data.get('items'), list):
                items = [it for it in data['items'] if isinstance(it, dict)]
        except (OSError, ValueError):
            items = []
    running = [
        j for j in (controller.state.get('async_research_jobs') or {}).values()
        if isinstance(j, dict) and j.get('status') == 'running'
    ]
    if not items and not running:
        return [], ''
    lines = [f'档案目录：`{store}`（只读共享，已去重持久化；需要详情可按路径读取全文）。']
    for it in items[-20:]:
        rid = it.get('id') or '-'
        q = str(it.get('question') or '').replace('\n', ' ')[:120]
        rp = it.get('report_path') or (str(store / it['report_file']) if it.get('report_file') else '-')
        lines.append(f'- **[{rid}]** {q} → `{rp}`')
        for sl in (it.get('summary_lines') or [])[:3]:
            lines.append(f'  - {str(sl).replace(chr(10), " ")[:260]}')
    for j in running:
        lines.append(f"- **[RUNNING {j.get('id')}]** {str(j.get('question') or '')[:120]}")
    return items, '\n'.join(lines)


def _validate_research_requests(controller, decision):
    reqs = decision.get('research_requests')
    if reqs is None:
        return []
    if not isinstance(reqs, list):
        raise ValueError('research_requests must be a list of objects or null')
    if reqs and controller.state['phase'] == 'closeout':
        raise ValueError('Closeout forbids new research_requests')
    cleaned = []
    for item in reqs:
        if not isinstance(item, dict):
            raise ValueError('Each research_requests item must be an object')
        q = item.get('question')
        if not isinstance(q, str) or not q.strip():
            raise ValueError('research_requests.question must be a non-empty string')
        domains = item.get('domains') if item.get('domains') is not None else []
        if not isinstance(domains, list) or any(not isinstance(d, str) for d in domains):
            raise ValueError('research_requests.domains must be a list of strings')
        seeds = item.get('seed_papers') if item.get('seed_papers') is not None else []
        if not isinstance(seeds, list) or any(not isinstance(s, str) for s in seeds):
            raise ValueError('research_requests.seed_papers must be a list of strings')
        yf = item.get('year_from')
        if yf is not None and (type(yf) is not int or yf < 1990 or yf > 2100):
            raise ValueError('research_requests.year_from must be an integer year or null')
        cleaned.append({
            'question': q.strip(),
            'domains': [d.strip() for d in domains if d.strip()],
            'seed_papers': [s.strip() for s in seeds if s.strip()],
            'year_from': yf,
        })
    return cleaned


def _start_async_research_process(controller, job):
    store = controller._research_store_dir()
    store.mkdir(parents=True, exist_ok=True)
    out_path = Path(job['output_path'])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, '-B', '-m', 'rsi_agent.host_tools.deep_research',
        '--question', job['question'],
        '--store', str(store),
        '--output', str(out_path),
        '--domains-json', json.dumps(job.get('domains') or [], ensure_ascii=False),
        '--seed-papers-json', json.dumps(job.get('seed_papers') or [], ensure_ascii=False),
        '--timeout', str(max(15.0, min(180.0, job['deadline_epoch'] - time.time()))),
    ]
    if job.get('context_hint'):
        cmd += ['--context-hint', str(job['context_hint'])]
    if job.get('year_from') is not None:
        cmd += ['--year-from', str(job['year_from'])]
    log_path = out_path.with_suffix('.log')
    with log_path.open('a', encoding='utf-8') as log:
        return subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)


def _queue_async_research(controller, requests_list, decision_id):
    if not requests_list:
        return
    from rsi_agent.host_tools.deep_research import research_dedup_key
    store = controller._research_store_dir()
    store.mkdir(parents=True, exist_ok=True)
    ctx_hint = controller._research_context_hint()
    existing_keys = set()
    idx_path = store / 'INDEX.json'
    if idx_path.is_file():
        try:
            for it in (read_json(idx_path).get('items') or []):
                if isinstance(it, dict) and it.get('normalized_key'):
                    existing_keys.add(it['normalized_key'])
        except (OSError, ValueError):
            pass
    jobs = controller.state.setdefault('async_research_jobs', {})
    for j in jobs.values():
        if isinstance(j, dict) and j.get('status') in ('running', 'completed') and j.get('normalized_key'):
            existing_keys.add(j['normalized_key'])
    max_concurrent = int(controller.config.get('max_async_research_jobs', 3) or 3)
    active_cnt = sum(1 for j in jobs.values() if isinstance(j, dict) and j.get('status') == 'running')
    for req in requests_list:
        key = research_dedup_key(
            req['question'],
            domains=req['domains'],
            year_from=req['year_from'],
            seed_papers=req.get('seed_papers'),
            context_hint=ctx_hint,
        )
        if key in existing_keys:
            controller.event('research.deduped', {'decision_id': decision_id, 'question': req['question'][:160], 'normalized_key': key})
            continue
        if active_cnt >= max_concurrent:
            controller.event('research.deferred_cap', {'decision_id': decision_id, 'question': req['question'][:160], 'active': active_cnt})
            break
        jid = f'ar-{len(jobs) + 1}-{uuid.uuid4().hex[:6]}'
        out_path = controller.root / 'control/async-research' / f'{jid}.json'
        dl = min(controller.research_deadline(), time.time() + 180.0)
        job = {
            'id': jid,
            'decision_id': decision_id,
            'question': req['question'],
            'domains': req['domains'],
            'seed_papers': req.get('seed_papers') or [],
            'year_from': req['year_from'],
            'context_hint': ctx_hint,
            'normalized_key': key,
            'output_path': str(out_path),
            'status': 'running',
            'started_epoch': time.time(),
            'deadline_epoch': dl,
        }
        proc = controller._start_async_research_process(job)
        job['pid'] = getattr(proc, 'pid', None)
        jobs[jid] = job
        controller.async_research_processes[jid] = proc
        existing_keys.add(key)
        active_cnt += 1
        controller.event('research.started', {'job_id': jid, 'decision_id': decision_id, 'question': req['question'][:160]})


def poll_jobs(controller, jobs):
    changed = False
    wake_director = False
    now = time.time()
    for jid, job in list(jobs.items()):
        if not isinstance(job, dict) or job.get('status') != 'running':
            continue
        proc = controller.async_research_processes.get(jid)
        out_path = Path(job['output_path'])
        expired = now >= float(job.get('deadline_epoch') or 0)
        done = (proc is not None and proc.poll() is not None) or (proc is None and out_path.is_file())
        if not done and not expired:
            continue
        if expired and proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        controller.async_research_processes.pop(jid, None)
        result = {}
        if out_path.is_file():
            try:
                result = read_json(out_path)
            except (OSError, ValueError):
                result = {}
        ok = isinstance(result, dict) and result.get('status') == 'ok'
        job['status'] = 'completed' if ok else ('timeout' if expired else 'failed')
        job['ended_epoch'] = time.time()
        if ok:
            job['research_id'] = result.get('research_id')
            job['report_path'] = result.get('store_report_path') or result.get('report_path')
            wake_director = True
        else:
            job['error'] = str(result.get('error') or result.get('error_type') or ('timeout' if expired else 'process_failed'))[:240]
        controller.event('research.completed', {
            'job_id': jid,
            'status': job['status'],
            'question': job.get('question', '')[:160],
            'report_path': job.get('report_path'),
        })
        changed = True
    return changed, wake_director
