"""Exploration telemetry and the shared progress board."""

import csv
import json
import math
from pathlib import Path
import re
import time

from rsi_agent.bridge import read_json
from rsi_agent.director_inputs import resolve_startpoint_lineage
from rsi_agent.director_outcomes import TERMINAL
from rsi_agent.director_ranking import primary_score


def _board_path(controller):
    return controller.root / 'live' / 'board' / 'BOARD.md'


def _candidate_csv_path(rec):
    if not isinstance(rec, dict):
        return None
    cand = (rec.get('return') or {}).get('candidate') or {}
    for key in ('path', 'delivery_path'):
        raw = cand.get(key)
        if not raw:
            continue
        p = Path(raw)
        if p.suffix.lower() == '.csv' and p.is_file():
            return p
    return None


def _candidate_diversity_vs_best(controller, best_rec, cand_rec):
    """Cheap cached prediction-diversity signal vs current best CSV (corr or row diff)."""
    p_best = _candidate_csv_path(best_rec)
    p_cand = _candidate_csv_path(cand_rec)
    if p_best is None or p_cand is None:
        return '-'
    try:
        st_b, st_c = p_best.stat(), p_cand.stat()
    except OSError:
        return '-'
    if st_b.st_size > 25 * 1024 * 1024 or st_c.st_size > 25 * 1024 * 1024:
        return '-'
    cache = getattr(controller, '_diversity_cache', None)
    if cache is None:
        cache = {}
        controller._diversity_cache = cache
    ck = (str(p_best), st_b.st_mtime_ns, st_b.st_size, str(p_cand), st_c.st_mtime_ns, st_c.st_size)
    if ck in cache:
        return cache[ck]
    res = '-'
    try:
        with p_best.open('r', encoding='utf-8', errors='replace', newline='') as fb, \
             p_cand.open('r', encoding='utf-8', errors='replace', newline='') as fc:
            rb, rc = csv.reader(fb), csv.reader(fc)
            hb = next(rb, None)
            hc = next(rc, None)
            if hb is not None and hc is not None:
                xs, ys = [], []
                total_rows = 0
                diff_rows = 0
                max_rows = 5000
                for row_b, row_c in zip(rb, rc):
                    if total_rows >= max_rows:
                        break
                    total_rows += 1
                    if row_b != row_c:
                        diff_rows += 1
                    start_col = 1 if len(row_b) >= 2 and len(row_c) >= 2 else 0
                    for vb, vc in zip(row_b[start_col:], row_c[start_col:]):
                        try:
                            fbv, fcv = float(vb), float(vc)
                            if math.isfinite(fbv) and math.isfinite(fcv):
                                xs.append(fbv)
                                ys.append(fcv)
                        except ValueError:
                            pass
                if total_rows < max_rows and (next(rb, None) is not None or next(rc, None) is not None):
                    res = '-'
                elif total_rows >= 2:
                    n = len(xs)
                    if n >= 3:
                        mx = sum(xs) / n
                        my = sum(ys) / n
                        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                        dx = sum((x - mx) ** 2 for x in xs)
                        dy = sum((y - my) ** 2 for y in ys)
                        denom = math.sqrt(dx * dy)
                        if denom > 1e-18:
                            r = max(-1.0, min(1.0, num / denom))
                            res = f'corr={r:.3f} [REDUNDANT]' if r > 0.995 else f'corr={r:.3f}'
                        elif diff_rows == 0:
                            res = 'corr=1.000 [REDUNDANT]'
                        else:
                            frac = diff_rows / total_rows
                            res = f'diff={frac * 100:.1f}% [REDUNDANT]' if frac < 0.005 else f'diff={frac * 100:.1f}%'
                    else:
                        frac = diff_rows / total_rows
                        res = f'diff={frac * 100:.1f}% [REDUNDANT]' if frac < 0.005 else f'diff={frac * 100:.1f}%'
    except (OSError, csv.Error, ValueError):
        res = '-'
    cache[ck] = res
    return res


def _find_verified_t0_ranked(ranking):
    """Locate the T0 startpoint row inside verified `ranking` (literal ID or host_qualified_startpoint)."""
    if not isinstance(ranking, dict):
        return None
    by_id = ranking.get('by_id')
    if isinstance(by_id, dict):
        direct = by_id.get('t0-baseline')
        if isinstance(direct, dict):
            return direct
    rows = ranking.get('scored') if isinstance(ranking.get('scored'), list) else (
        list(by_id.values()) if isinstance(by_id, dict) else []
    )
    for row in rows:
        if not isinstance(row, dict):
            continue
        rec = row.get('record') if isinstance(row.get('record'), dict) else {}
        if (
            row.get('id') == 't0-baseline'
            or row.get('task_id') == 't0-baseline'
            or row.get('source') == 'host_qualified_startpoint'
            or rec.get('source') == 'host_qualified_startpoint'
        ):
            return row
    return None


def _exploration_health(controller, scores=None, ranking=None):
    scores = controller._mid_public_score_map() if scores is None else scores
    mode = ((controller.config.get('selection') or {}).get('mode')
            or (controller.config.get('evaluation') or {}).get('mode')
            or (controller.config.get('task') or {}).get('metrics', {}).get('direction', 'max'))
    sign = 1.0 if mode == 'max' else -1.0
    common_sp = str((controller.root / 'inputs/startpoint').resolve())
    tasks = controller.state.get('tasks', {})
    candidates = controller.state.get('candidates', [])

    if ranking is None:
        ranking = controller.rank_candidates(scores=scores)
    ranked_by_id = ranking.get('by_id') if isinstance(ranking, dict) else {}

    seen_shas = {}
    noop_of = {}
    cand_by_task = {}
    for idx, rec in enumerate(candidates):
        rec_id = rec.get('id') or rec.get('task_id') or str(idx)
        tid = rec.get('task_id', '')
        ret = rec.get('return') or {}
        dev_val, _ = controller._primary_score(ret)
        ranked_row = ranked_by_id.get(rec_id) if isinstance(ranked_by_id, dict) else None
        raw_pub = ranked_row.get('public_score') if isinstance(ranked_row, dict) else None
        pub_val = (
            float(raw_pub)
            if (controller._is_competition() and type(raw_pub) in (int, float) and math.isfinite(raw_pub))
            else None
        )
        sha = rec.get('candidate_sha256')
        if not sha and rec.get('source') != 'host_qualified_startpoint':
            cpath = (ret.get('candidate') or {}).get('path')
            full_sha = controller._cached_file_sha256(cpath) if cpath else None
            sha = full_sha[:16] if full_sha else None
        if sha:
            if sha in seen_shas:
                noop_of[rec_id] = seen_shas[sha]
            else:
                seen_shas[sha] = rec_id
        cand_by_task.setdefault(tid, []).append((rec_id, dev_val, pub_val, sha, rec))

    top = ranking['eligible'][0] if ranking['eligible'] else None
    best_id = top['id'] if top else None
    best_tid = top['task_id'] if top else None
    best_rec_obj = top.get('record') if top else None
    best_sha = best_rec_obj.get('candidate_sha256') if best_rec_obj else None
    best_family = best_rec_obj.get('family') if best_rec_obj else None
    best_ws = None
    if best_tid and best_tid in tasks:
        best_ws = str(Path(tasks[best_tid]['workspace']).resolve())
    elif top is not None:
        best_ws = common_sp

    # Transitive anchored descendant set rooted at best_ws (excluding deanchor=True branches).
    anchored_ws = {best_ws} if best_ws else {common_sp}
    for entry in tasks.values():
        is_deanchor = bool(entry.get('deanchor') or (entry.get('task') or {}).get('deanchor'))
        src = str(Path(entry.get('source') or (entry.get('task') or {}).get('startpoint') or common_sp).resolve())
        if not is_deanchor and src in anchored_ws and entry.get('workspace'):
            anchored_ws.add(str(Path(entry['workspace']).resolve()))

    stepping_by_fam = {}
    stepping_ws = set()
    if best_rec_obj is None and best_id is not None:
        best_rec_obj = next((r for r in candidates if (r.get('id') or r.get('task_id')) == best_id), None)
    family_elites_by_fam = {}
    for rec in candidates:
        rec_id = rec.get('id') or rec.get('task_id') or ''
        if rec_id in noop_of or rec.get('source') == 'host_qualified_startpoint':
            continue
        tid = rec.get('task_id', '')
        t_entry = tasks.get(tid)
        if not t_entry or t_entry.get('status') not in TERMINAL:
            continue
        ws_path = Path(t_entry['workspace']).resolve()
        if not ws_path.is_dir():
            continue
        ws = str(ws_path)
        dev_val, _ = controller._primary_score(rec.get('return') or {})
        if dev_val is None:
            continue
        sha = rec.get('candidate_sha256')
        fam = rec.get('family') or (t_entry.get('task') or {}).get('line_id') or tid
        cand_path = str(((rec.get('return') or {}).get('candidate') or {}).get('path') or ws)
        prev_fe = family_elites_by_fam.get(fam)
        if prev_fe is None or sign * (dev_val - prev_fe['local_dev']) > 1e-12:
            family_elites_by_fam[fam] = {
                'id': rec_id,
                'family': fam,
                'local_dev': dev_val,
                'artifact': cand_path,
                'workspace': ws,
                'diversity': 'BEST' if rec_id == best_id else controller._candidate_diversity_vs_best(best_rec_obj, rec),
            }
        if rec_id == best_id:
            continue
        if ws in anchored_ws or ws == common_sp:
            continue
        if best_sha and sha and sha == best_sha:
            continue
        if not best_sha and best_family and fam == best_family:
            continue
        stepping_ws.add(ws)
        prev = stepping_by_fam.get(fam)
        if prev is None or sign * (dev_val - prev['local_dev']) > 1e-12:
            stepping_by_fam[fam] = {'id': rec_id, 'family': fam, 'local_dev': dev_val, 'workspace': ws}

    target_sota = None
    for src_cfg in (controller.config.get('selection') or {}, controller.config.get('task') or {}):
        raw_t = src_cfg.get('target_sota') if isinstance(src_cfg, dict) else None
        if type(raw_t) in (int, float) and math.isfinite(raw_t):
            target_sota = float(raw_t)
            break
    min_closure_ratio = 0.01
    for src_cfg in (controller.config.get('selection') or {}, controller.config.get('task') or {}):
        raw_r = src_cfg.get('min_gap_closure_ratio') if isinstance(src_cfg, dict) else None
        if type(raw_r) in (int, float) and math.isfinite(raw_r) and float(raw_r) > 0:
            min_closure_ratio = float(raw_r)
            break

    mg_key = (controller.config.get('selection') or {}).get('marginal_gain_key')
    mid_cfg = controller.config.get('mid_submissions') or {}
    pub_sota = mid_cfg.get('public_sota_score')
    pub_sota_val = float(pub_sota) if (type(pub_sota) in (int, float) and math.isfinite(pub_sota)) else None
    t0_pub_val = None
    if controller._is_competition():
        t0_ranked = _find_verified_t0_ranked(ranking)
        t0_lb_raw = t0_ranked.get('public_score') if isinstance(t0_ranked, dict) else None
        if type(t0_lb_raw) in (int, float) and math.isfinite(t0_lb_raw):
            t0_pub_val = float(t0_lb_raw)
    # Dual-ruler LB scale is active whenever MID submissions, T0 LB, or Public SOTA LB are declared.
    # On dual-ruler competitions, `target_sota` is on the LB scale and MUST NEVER subtract local `dev`.
    lb_scale_active = bool(mid_cfg.get('enabled')) or (t0_pub_val is not None) or (pub_sota_val is not None)

    sp_lineage = resolve_startpoint_lineage(controller.config, controller.root / 'inputs')
    hist_anchor = (sp_lineage or {}).get('historical_anchor') if isinstance((sp_lineage or {}).get('historical_anchor'), dict) else None
    runnable_parent = (sp_lineage or {}).get('runnable_code_parent') if isinstance((sp_lineage or {}).get('runnable_code_parent'), dict) else None

    t0_dev_val = None
    runnable_parent_dev = None
    if runnable_parent and type(runnable_parent.get('dev_score')) in (int, float) and math.isfinite(runnable_parent['dev_score']):
        runnable_parent_dev = float(runnable_parent['dev_score'])
    thresh_ref = ((controller.config.get('task') or {}).get('metrics') or {}).get('threshold_reference')
    if type(thresh_ref) in (int, float) and math.isfinite(thresh_ref):
        t0_dev_val = float(thresh_ref)
    elif runnable_parent_dev is not None:
        t0_dev_val = runnable_parent_dev
    elif hist_anchor and type(hist_anchor.get('dev_score')) in (int, float) and math.isfinite(hist_anchor['dev_score']):
        t0_dev_val = float(hist_anchor['dev_score'])

    running_dev = None
    running_pub = t0_pub_val
    running_mg = 0.0
    for rec in candidates:
        if rec.get('source') == 'host_qualified_startpoint':
            dv, _ = controller._primary_score(rec.get('return') or {})
            if dv is not None and (running_dev is None or sign * (dv - running_dev) > 1e-9):
                running_dev = dv
                if t0_dev_val is None:
                    t0_dev_val = dv
            if mg_key:
                mg0 = controller._marginal_gain(rec.get('return') or {}, mg_key)
                if mg0 is not None and mg0 > running_mg:
                    running_mg = mg0
    if running_dev is None and runnable_parent_dev is not None:
        running_dev = runnable_parent_dev
    elif running_dev is None and t0_dev_val is not None:
        running_dev = t0_dev_val
    streak = 0
    micro_gain_count = 0
    last_gap_closure = None
    deanchor_count = 0
    active_explore = False
    for tid, entry in tasks.items():
        is_deanchor = bool(entry.get('deanchor') or (entry.get('task') or {}).get('deanchor'))
        if is_deanchor:
            deanchor_count += 1
        src = str(Path(entry.get('source') or (entry.get('task') or {}).get('startpoint') or common_sp).resolve())
        is_explore = is_deanchor or (src in stepping_ws) or bool(entry.get('research_explore'))
        if entry.get('status') in ('pending', 'running', 'evaluating'):
            if is_explore:
                active_explore = True
            continue
        if entry.get('status') not in TERMINAL:
            continue
        prev_dev = running_dev
        prev_pub = running_pub
        improved = False
        meaningful_improved = False
        for _, dv, pv, _, rec_obj in cand_by_task.get(tid, []):
            mg_val = controller._marginal_gain(rec_obj.get('return') or {}, mg_key) if mg_key else None
            if mg_key and mg_val is not None and mg_val > running_mg + 1e-9:
                running_mg = mg_val
                improved = True
                meaningful_improved = True
            if dv is not None and (running_dev is None or sign * (dv - running_dev) > 1e-9):
                gain = sign * (dv - prev_dev) if prev_dev is not None else None
                # Only use `target_sota` against local `dev` when the task is NOT on a separate LB scale.
                rem_gap = (
                    sign * (target_sota - prev_dev)
                    if (not lb_scale_active and target_sota is not None and prev_dev is not None)
                    else None
                )
                running_dev = dv
                improved = True
                if not mg_key:
                    if rem_gap is not None and rem_gap > 1e-6 and gain is not None:
                        closure = gain / rem_gap
                        last_gap_closure = closure
                        if closure >= min_closure_ratio:
                            meaningful_improved = True
                    else:
                        meaningful_improved = True
            if pv is not None and (running_pub is None or sign * (pv - running_pub) > 1e-9):
                gain = sign * (pv - prev_pub) if prev_pub is not None else None
                rem_gap = sign * (target_sota - prev_pub) if (target_sota is not None and prev_pub is not None) else None
                running_pub = pv
                improved = True
                if rem_gap is not None and rem_gap > 1e-6 and gain is not None:
                    closure = gain / rem_gap
                    last_gap_closure = closure
                    if closure >= min_closure_ratio:
                        meaningful_improved = True
                else:
                    meaningful_improved = True
        if meaningful_improved or (is_explore and entry.get('status') == 'completed'):
            streak = 0
        else:
            streak += 1
            if improved and not meaningful_improved:
                micro_gain_count += 1

    # Reconcile running_pub with verified ranking eligible rows (never raw score-map aliases).
    if controller._is_competition() and isinstance(ranking, dict):
        for row in (ranking.get('eligible') or []):
            rv = row.get('public_score') if isinstance(row, dict) else None
            if type(rv) in (int, float) and math.isfinite(rv):
                rv_f = float(rv)
                if running_pub is None or sign * (rv_f - running_pub) > 1e-9:
                    running_pub = rv_f

    # Strictly isolate LB vs Dev scales: when LB scale is active, NEVER compute gap_to_sota from local dev!
    lb_remaining_gap = (
        sign * (target_sota - running_pub)
        if (target_sota is not None and running_pub is not None)
        else None
    )
    lb_gap_to_public_sota = (
        sign * (pub_sota_val - running_pub)
        if (pub_sota_val is not None and running_pub is not None)
        else None
    )
    dev_remaining_gap = (
        sign * (target_sota - running_dev)
        if (not lb_scale_active and target_sota is not None and running_dev is not None)
        else None
    )
    dev_delta_vs_t0 = (
        sign * (running_dev - t0_dev_val)
        if (running_dev is not None and t0_dev_val is not None)
        else None
    )
    dev_delta_vs_runnable_parent = (
        sign * (running_dev - runnable_parent_dev)
        if (running_dev is not None and runnable_parent_dev is not None)
        else None
    )
    remaining_gap = lb_remaining_gap if lb_scale_active else dev_remaining_gap
    principle_collapse = bool(
        (target_sota is not None and remaining_gap is not None and remaining_gap > 1e-6 and streak >= 3)
        or (mg_key is not None and streak >= 3)
    )
    stepping_stones = sorted(stepping_by_fam.values(), key=lambda x: -sign * x['local_dev'])[:5]
    family_elites = sorted(family_elites_by_fam.values(), key=lambda x: -sign * x['local_dev'])[:6]
    # Ensemble window: last <=20% of research wall clock when >=2 distinct families exist
    # and no multi-inspiration crossover/ensemble task has been dispatched yet.
    ensemble_window = False
    if controller._is_competition() and len(family_elites) >= 2:
        started = float(controller.config.get('started_epoch') or 0)
        research_dl = controller.research_deadline()
        total_wall = (
            max(0.0, research_dl - started)
            if started > 0
            else float((controller.config.get('budget') or {}).get('time_limit_seconds') or 0)
        )
        rem_wall = max(0.0, research_dl - time.time())
        has_crossover = any(
            len((e.get('task') or {}).get('inspiration_ids') or []) >= 2
            and e.get('status') in ('pending', 'running', 'evaluating', 'completed')
            for e in tasks.values()
        )
        if total_wall > 0 and 0 < rem_wall <= 0.20 * total_wall and not has_crossover:
            ensemble_window = True
    return {
        'best_candidate': best_id,
        'best_workspace': best_ws,
        'anchor_no_gain_streak': streak,
        'micro_gain_count': micro_gain_count,
        'marginal_gain_key': mg_key,
        'best_marginal_gain': round(running_mg, 8) if mg_key else None,
        'target_sota': target_sota,
        'lb_scale_active': lb_scale_active,
        'remaining_gap': round(remaining_gap, 8) if remaining_gap is not None else None,
        'lb_remaining_gap': round(lb_remaining_gap, 8) if lb_remaining_gap is not None else None,
        'lb_gap_to_public_sota': round(lb_gap_to_public_sota, 8) if lb_gap_to_public_sota is not None else None,
        'best_dev': round(running_dev, 8) if running_dev is not None else None,
        't0_dev': round(t0_dev_val, 8) if t0_dev_val is not None else None,
        'runnable_parent_dev': round(runnable_parent_dev, 8) if runnable_parent_dev is not None else None,
        'dev_delta_vs_t0': round(dev_delta_vs_t0, 8) if dev_delta_vs_t0 is not None else None,
        'dev_delta_vs_runnable_parent': round(dev_delta_vs_runnable_parent, 8) if dev_delta_vs_runnable_parent is not None else None,
        'our_best_lb': round(running_pub, 8) if running_pub is not None else None,
        't0_lb': round(t0_pub_val, 8) if t0_pub_val is not None else None,
        'public_sota_lb': round(pub_sota_val, 8) if pub_sota_val is not None else None,
        'startpoint_lineage': sp_lineage,
        'last_gap_closure_pct': round(last_gap_closure * 100.0, 3) if last_gap_closure is not None else None,
        'principle_collapse': principle_collapse,
        'noop_count': len(noop_of),
        'noop_of': noop_of,
        'deanchor_count': deanchor_count,
        'total_dispatches': len(tasks),
        'active_explore_slot': active_explore,
        'stepping_stones': stepping_stones,
        'stepping_stone_workspaces': sorted(stepping_ws),
        'family_elites': family_elites,
        'ensemble_window': ensemble_window,
        'dual_island_gate_active': streak >= 3 and not active_explore,
    }


def _mid_timing_facts(controller):
    now = time.time()
    time_to_closeout_min = round(max(0.0, controller.research_deadline() - now) / 60.0, 1)
    mid_idle_since_unlock_min = None
    mid_cfg = controller.config.get('mid_submissions') or {}
    if mid_cfg.get('enabled'):
        quota = controller.state.get('mid_quota') or {}
        max_mid = int(quota.get('max_mid') or 0)
        unlock_ep = quota.get('checked_epoch')
        ledger_path = controller.root / 'control' / 'MID_LEDGER.json'
        non_t0_submitted = 0
        if ledger_path.is_file():
            try:
                raw = read_json(ledger_path)
                if max_mid <= 0:
                    max_mid = int(raw.get('max_mid') or (raw.get('quota') or {}).get('max_mid') or 0)
                if unlock_ep is None:
                    unlock_ep = (raw.get('quota') or {}).get('checked_epoch')
                for item in (raw.get('items') or {}).values():
                    if isinstance(item, dict) and item.get('task_id') != 't0-baseline' and item.get('phase') != 'rejected_quota':
                        non_t0_submitted += 1
            except (OSError, ValueError, TypeError):
                pass
        if max_mid >= 1 and non_t0_submitted == 0:
            anchor = float(unlock_ep) if unlock_ep is not None else float(controller.config.get('started_epoch') or now)
            mid_idle_since_unlock_min = round(max(0.0, now - anchor) / 60.0, 1)
    return {
        'time_to_closeout_min': time_to_closeout_min,
        'mid_idle_since_unlock_min': mid_idle_since_unlock_min,
    }


def _count_pre_run_orientation_calls(events_path):
    """Count tool calls before the first write/train/run action in a native events.jsonl."""
    p = Path(events_path)
    if not p.is_file():
        return None
    run_cmd_re = re.compile(
        r'(?:^|[;&|]\s*)(?:python3?|pytest|uv\s+run|torchrun|accelerate|bash\s+\S+\.sh|sh\s+\S+\.sh)'
        r'|(?:\btee\b|<<\s*[\'"]?[A-Za-z_]|>>?\s*\S+\.(?:py|sh|json|csv|md))',
        re.I,
    )
    orient = 0
    saw_any = False
    try:
        text = p.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        et = ev.get('type')
        if et == 'item.completed' and isinstance(ev.get('item'), dict):
            it = ev['item']
            itype = it.get('type')
            if itype == 'file_change':
                return orient if saw_any else 0
            if itype == 'mcp_tool_call':
                saw_any = True
                tname = str(it.get('tool') or '')
                if tname in ('gpu_run', 'stage_mid', '3lc_run'):
                    return orient
                orient += 1
            elif itype == 'command_execution':
                saw_any = True
                cmd = str(it.get('command') or '')
                if run_cmd_re.search(cmd):
                    return orient
                orient += 1
        elif et == 'assistant' and isinstance(ev.get('message'), dict):
            for block in (ev['message'].get('content') or []):
                if not isinstance(block, dict) or block.get('type') != 'tool_use':
                    continue
                saw_any = True
                name = str(block.get('name') or '')
                inp = block.get('input') if isinstance(block.get('input'), dict) else {}
                if name in ('write_file', 'edit_file', 'submit_final_output') or name.endswith(('gpu_run', 'stage_mid', '3lc_run')):
                    return orient
                if name in ('bash', 'run_command', 'shell') and run_cmd_re.search(str(inp.get('command') or '')):
                    return orient
                orient += 1
    return orient if saw_any else None


def _task_granularity_stats(controller):
    """Lightweight task-granularity summary for BOARD.md (new_tasks, wall_med_min, orient_calls_med)."""
    tasks = controller.state.get('tasks') or {}
    new_tasks = len(tasks)
    wall_mins = []
    orient_vals = []
    cache = getattr(controller, '_orient_calls_cache', None)
    if cache is None:
        cache = {}
        controller._orient_calls_cache = cache
    for tid, entry in tasks.items():
        if not isinstance(entry, dict):
            continue
        ret_ep = entry.get('returned_epoch')
        start_ep = entry.get('first_started_epoch')
        if start_ep is None and entry.get('deadline_epoch') and (entry.get('task') or {}).get('budget', {}).get('seconds'):
            start_ep = float(entry['deadline_epoch']) - float(entry['task']['budget']['seconds'])
        if isinstance(ret_ep, (int, float)) and isinstance(start_ep, (int, float)) and ret_ep >= start_ep:
            wall_mins.append((float(ret_ep) - float(start_ep)) / 60.0)
        ev_dir = entry.get('evidence')
        if ev_dir and entry.get('status') in TERMINAL:
            ev_path = Path(ev_dir) / 'events.jsonl'
            if ev_path.is_file():
                try:
                    st = ev_path.stat()
                    ck = (str(ev_path), st.st_mtime_ns, st.st_size)
                except OSError:
                    ck = None
                if ck is not None:
                    if ck not in cache:
                        cache[ck] = _count_pre_run_orientation_calls(ev_path)
                    val = cache[ck]
                    if val is not None:
                        orient_vals.append(val)

    def _med(vals):
        if not vals:
            return None
        s = sorted(vals)
        m = len(s) // 2
        return float(s[m]) if len(s) % 2 else (s[m - 1] + s[m]) / 2.0

    wall_med = _med(wall_mins)
    orient_med = _med(orient_vals)
    return {
        'new_tasks': new_tasks,
        'returned_tasks': len(wall_mins),
        'wall_med_min': round(wall_med, 1) if wall_med is not None else None,
        'orient_calls_med': round(orient_med, 1) if orient_med is not None else None,
    }


def _gpu_idle_stats(controller):
    """Compute live GPU usage (and idle fraction only for dedicated GPU runs)."""
    gpu_budget = int(controller.config['budget'].get('gpu_seconds', 0) or 0)
    if gpu_budget <= 0:
        return None
    started = float(controller.config.get('started_epoch') or time.time())
    now = min(time.time(), controller.research_deadline())
    elapsed = max(1.0, now - started)
    gpu_wall = float((controller.budget.data.get('gpu_job_wall_seconds') or 0.0) if hasattr(controller, 'budget') else 0.0)
    binding = (controller.config.get('mcp') or {}).get('binding') if isinstance(controller.config.get('mcp'), dict) else {}
    is_dedicated = bool(
        controller.config.get('gpu_dedicated')
        or str(controller.config.get('gpu_mode') or '').lower() == 'dedicated'
        or (isinstance(binding, dict) and str(binding.get('gpu_mode') or '').lower() == 'dedicated')
    )
    out = {
        'gpu_mode': 'dedicated' if is_dedicated else 'on_demand_pool',
        'gpu_wall_seconds': round(gpu_wall, 1),
        'gpu_budget_seconds': gpu_budget,
        'elapsed_seconds': round(elapsed, 1),
    }
    if is_dedicated:
        gpu_slots = max(1, int(controller.config.get('gpu_count') or (binding.get('gpu_count') if isinstance(binding, dict) else 0) or 1))
        util = min(1.0, max(0.0, gpu_wall / (elapsed * gpu_slots)))
        idle_frac = round(1.0 - util, 4)
        out.update(
            gpu_slots=gpu_slots,
            gpu_idle_fraction=idle_frac,
            gpu_idle_pct=round(idle_frac * 100.0, 1),
        )
    return out


def render_shared_board(*, config, state, startpoint, ranking, health, t0_lb, diagnostics,
                        timing, granularity, gpu_stats):
    dg = diagnostics
    gran = granularity
    noop_of = health['noop_of']
    mode = ((config.get('selection') or {}).get('mode')
            or (config.get('task') or {}).get('metrics', {}).get('direction', 'max'))
    t0_ranked = _find_verified_t0_ranked(ranking)
    t0_desc = 'Current T0 startpoint'
    if t0_ranked and t0_ranked.get('default_delivery_file'):
        sha_tag = f"#{t0_ranked['default_delivery_sha256'][:10]}" if t0_ranked.get('default_delivery_sha256') else ''
        t0_desc = f"Current T0 startpoint ({t0_ranked['default_delivery_file']}{sha_tag})"
    t0_dev_cell = (
        f"{float(health['t0_dev']):.6f}"
        if type(health.get('t0_dev')) in (int, float) and math.isfinite(health['t0_dev'])
        else '-'
    )
    eff_t0_lb = t0_ranked.get('public_score') if isinstance(t0_ranked, dict) else None
    t0_row = (
        't0-baseline', 'baseline', 'ready', t0_dev_cell,
        f'{float(eff_t0_lb):.6f}' if type(eff_t0_lb) in (int, float) and math.isfinite(eff_t0_lb) else 'pending',
        t0_desc, str(startpoint),
    )
    entries = []
    unc_map = (dg.get('candidate_uncertainty') or {}) if isinstance(dg, dict) else {}
    cand_tids = set()
    for idx, rec in enumerate(state.get('candidates', [])):
        tid = rec.get('task_id', '')
        cand_tids.add(tid)
        rec_id = rec.get('id', tid)
        if rec_id == 't0-baseline' or tid == 't0-baseline':
            continue
        ret = rec.get('return') or {}
        dev_val, _ = primary_score(config, ret)
        ranked_row = ranking['by_id'].get(rec_id) or {}
        pub_val = ranked_row.get('public_score')
        ws = (state.get('tasks', {}).get(tid) or {}).get('workspace', '-')
        line = (state.get('tasks', {}).get(tid) or {}).get('task', {}).get('line_id', rec.get('family', '-'))
        summary = str(ret.get('conclusion') or ret.get('reason') or '').replace('\n', ' ').replace('|', '/')[:100]
        if (summary.startswith('Candidate files registered; Host scoring and delivery qualification pending')
                and dev_val is not None):
            dv_ok = (ret.get('delivery_validation') or {}).get('valid') is not False
            summary = f"Host-verified dev={dev_val:.6f} (delivery={'valid' if dv_ok else 'invalid'})"
        if ranked_row.get('lb_source') == 'ledger_unretrievable' and ranked_row.get('unretrievable_public_score') is not None:
            summary = f"[LB_UNAVAILABLE={ranked_row['unretrievable_public_score']:.6g}] {summary}"[:100]
        elif ranked_row.get('file_match') is False and ranked_row.get('scored_file'):
            summary = f"[LB_FILE={ranked_row['scored_file']}] {summary}"[:100]
        if rec_id in noop_of:
            summary = f"[NO-OP={noop_of[rec_id]}] {summary}"[:100]
        parity_st = (rec.get('parity') or {}).get('status')
        if parity_st in ('FAIL', 'WARN'):
            summary = f"[PARITY_{parity_st}] {summary}"[:100]
        unc = unc_map.get(rec_id)
        if isinstance(unc, dict):
            if unc.get('diff_vs_best'):
                summary = f"[diff={unc['diff_vs_best']}] {summary}"[:100]
            elif unc.get('approx_se') is not None:
                summary = f"[±{unc['approx_se']:.3f}, n={unc['n']}] {summary}"[:100]
        entries.append((idx, pub_val, dev_val, (
            str(rec_id), str(line), str(ret.get('status') or '-'),
            f'{dev_val:.6f}' if dev_val is not None else '-',
            f'{pub_val:.6f}' if pub_val is not None else '-',
            summary or '-', str(ws),
        )))
    # Include terminal refuted/failed/blocked/stopped/budget_exhausted tasks with no candidate so peers see dead ends and partial work.
    offset = len(entries)
    for tid, t_entry in state.get('tasks', {}).items():
        if tid in cand_tids or t_entry.get('status') not in TERMINAL:
            continue
        ret = t_entry.get('return') or {}
        line = (t_entry.get('task') or {}).get('line_id', tid)
        st_lbl = str(t_entry.get('status') or '-')
        raw_sum = str(ret.get('reason') or ret.get('conclusion') or st_lbl).replace('\n', ' ').replace('|', '/')
        if st_lbl == 'refuted':
            prefix = '[REFUTED] '
        elif ret.get('outcome_group') == 'INFRA_CTRL':
            prefix = '[INFRA_FAILED] '
        elif st_lbl in ('budget_exhausted', 'stopped') and t_entry.get('partial_files'):
            prefix = f"[PARTIAL:{len(t_entry['partial_files'])} files] "
        else:
            prefix = ''
        summary = (prefix + raw_sum)[:100]
        entries.append((offset, None, None, (
            str(tid), str(line), st_lbl, '-', '-',
            summary or '-', str(t_entry.get('workspace', '-')),
        )))
        offset += 1

    # Pin top-5 scored entries (real_LB first, then local_dev) + latest 35 rows.
    scored_entries = [e for e in entries if e[1] is not None or e[2] is not None]
    sign = -1.0 if mode == 'max' else 1.0
    scored_entries.sort(key=lambda e: (
        0 if e[1] is not None else 1,
        sign * e[1] if e[1] is not None else 0.0,
        sign * e[2] if e[2] is not None else 0.0,
        e[0],
    ))
    pinned_ids = {e[0] for e in scored_entries[:5]}
    pinned_rows = [e[3] for e in scored_entries[:5]]
    recent_rows = [e[3] for e in entries if e[0] not in pinned_ids][-35:]
    stones_note = ', '.join(f"{s['family']}({s['id']}={s['local_dev']:.4f})" for s in health['stepping_stones'][:3]) or 'none'
    our_lb_vals = [float(eff_t0_lb)] if (type(eff_t0_lb) in (int, float) and math.isfinite(eff_t0_lb)) else []
    for row in (ranking.get('eligible') or []):
        rv = row.get('public_score') if isinstance(row, dict) else None
        if type(rv) in (int, float) and math.isfinite(rv):
            our_lb_vals.append(float(rv))
    our_best_lb = (min(our_lb_vals) if mode == 'min' else max(our_lb_vals)) if our_lb_vals else None
    mid_cfg = config.get('mid_submissions') or {}
    pub_sota = mid_cfg.get('public_sota_score')
    pub_ref = str(mid_cfg.get('public_sota_ref') or '').strip()
    lb_compare_note = ''
    if type(pub_sota) in (int, float) and math.isfinite(pub_sota):
        our_txt = f"{our_best_lb:.5f}" if our_best_lb is not None else 'pending'
        ref_txt = f"({pub_ref})" if pub_ref else ''
        pub_ahead = our_best_lb is not None and ((float(pub_sota) < our_best_lb) if mode == 'min' else (float(pub_sota) > our_best_lb))
        ahead_tag = ' **PUBLIC_SOTA_AHEAD**' if pub_ahead else ''
        lb_compare_note = f" | LB: our_best_lb={our_txt}, public_sota_lb={float(pub_sota):.5f}{ref_txt}{ahead_tag}"
    elif our_best_lb is not None:
        lb_compare_note = f" | LB: our_best_lb={our_best_lb:.5f}"
    if health.get('lb_scale_active') and health.get('lb_remaining_gap') is not None:
        lb_compare_note += f", lb_gap_to_target={health['lb_remaining_gap']:.5f}"
    elif not health.get('lb_scale_active') and health.get('remaining_gap') is not None:
        lb_compare_note += f" | gap_to_sota={health['remaining_gap']:.5f}"
    dev_parts = []
    if type(health.get('best_dev')) in (int, float) and math.isfinite(health['best_dev']):
        dev_parts.append(f"best_dev={health['best_dev']:.6f}")
    if type(health.get('t0_dev')) in (int, float) and math.isfinite(health['t0_dev']):
        dev_parts.append(f"t0_dev={health['t0_dev']:.6f}")
    if type(health.get('runnable_parent_dev')) in (int, float) and math.isfinite(health['runnable_parent_dev']):
        dev_parts.append(f"runnable_parent_dev={health['runnable_parent_dev']:.6f}")
    if type(health.get('dev_delta_vs_runnable_parent')) in (int, float) and math.isfinite(health['dev_delta_vs_runnable_parent']):
        dev_parts.append(f"delta_vs_parent={health['dev_delta_vs_runnable_parent']:+.6f}")
    elif type(health.get('dev_delta_vs_t0')) in (int, float) and math.isfinite(health['dev_delta_vs_t0']):
        dev_parts.append(f"delta_vs_t0={health['dev_delta_vs_t0']:+.6f}")
    dev_compare_note = f" | DEV: {', '.join(dev_parts)}" if dev_parts else ''
    sota_note = ''
    if health.get('best_marginal_gain') is not None:
        sota_note += f" | marginal_gain={health['best_marginal_gain']:.6f}"
    if health.get('last_gap_closure_pct') is not None:
        sota_note += f" | last_closure={health['last_gap_closure_pct']:.2f}%"
    if health.get('principle_collapse'):
        sota_note += ' | **PRINCIPLE_COLLAPSE**'
    gate_note = (
        ' | **PLATEAU_ADVISORY** (streak>=3; prefer orthogonal donor+blend gain, Top-K weak subproblem+merge, or crossover over full blind rewrite)'
        if health['dual_island_gate_active'] else ''
    )
    ens_note = (
        f" | **ENSEMBLE_WINDOW** (<=20% budget left, {len(health['family_elites'])} diverse families ready — dispatch 1 standard-tier blend/union task)"
        if health.get('ensemble_window') else ''
    )
    diag_note = ''
    if isinstance(dg, dict):
        pv = dg['protocol_validity']
        pv_str = f"{pv['status']}({pv['concordant_pairs']}/{pv['total_pairs']})" if pv['total_pairs'] else pv['status']
        ex_cnt = len(dg['noop_exhausted_tasks'])
        diag_note = f" | cv_validity={pv_str}" + (f" | noop_flagged={ex_cnt}" if ex_cnt else '')
    timing_note = ''
    if timing is not None:
        timing_note = f" | time_to_closeout_min={timing['time_to_closeout_min']:.1f}"
        if timing['mid_idle_since_unlock_min'] is not None:
            timing_note += f" | mid_idle_since_unlock_min={timing['mid_idle_since_unlock_min']:.1f}"
    gran_note = f" | new_tasks={gran['new_tasks']}"
    if gran['wall_med_min'] is not None:
        gran_note += f" | wall_med={gran['wall_med_min']:.1f}m"
    if gran['orient_calls_med'] is not None:
        gran_note += f" | orient_calls_med={gran['orient_calls_med']:.1f}"
    gpu_note = ''
    if gpu_stats is not None:
        if gpu_stats['gpu_mode'] == 'dedicated':
            gpu_note = f" | gpu_used={gpu_stats['gpu_wall_seconds']:.0f}s/{gpu_stats['gpu_budget_seconds']}s | gpu_idle={gpu_stats['gpu_idle_pct']:.0f}%"
        else:
            gpu_note = f" | gpu_used={gpu_stats['gpu_wall_seconds']:.0f}s/{gpu_stats['gpu_budget_seconds']}s (on-demand)"
    health_line = (
        f"> **Exploration Health**: best={health['best_candidate'] or 't0-baseline'}{lb_compare_note}{dev_compare_note} | "
        f"anchor_no_gain_streak={health['anchor_no_gain_streak']} | no_op={health['noop_count']} | "
        f"deanchor={health['deanchor_count']}/{health['total_dispatches']} | "
        f"stepping_stones={stones_note}{sota_note}{diag_note}{timing_note}{gran_note}{gpu_note}{gate_note}{ens_note}"
    )
    sp_lineage = health.get('startpoint_lineage') or resolve_startpoint_lineage(config, Path(startpoint).parent if startpoint else None)
    lineage_lines = []
    if isinstance(sp_lineage, dict):
        hist = sp_lineage.get('historical_anchor') if isinstance(sp_lineage.get('historical_anchor'), dict) else None
        runp = sp_lineage.get('runnable_code_parent') if isinstance(sp_lineage.get('runnable_code_parent'), dict) else None
        if hist or runp:
            parts = []
            if runp:
                r_dev = f"{runp['dev_score']:.6f}" if type(runp.get('dev_score')) in (int, float) else '-'
                r_lb = f"{runp['public_score']:.5f}" if type(runp.get('public_score')) in (int, float) else (
                    f"lineage={runp['lineage_public_score']:.5f}" if type(runp.get('lineage_public_score')) in (int, float) else 'pending'
                )
                parts.append(
                    f"runnable_code_parent=`{runp.get('id', '-')}`(dev={r_dev}, LB={r_lb}, elig={runp.get('eligibility', 'runnable')})"
                )
            if hist:
                h_dev = f"{hist['dev_score']:.6f}" if type(hist.get('dev_score')) in (int, float) else '-'
                h_lb = f"{hist['public_score']:.5f}" if type(hist.get('public_score')) in (int, float) else '-'
                parts.append(
                    f"historical_anchor=`{hist.get('id', '-')}`(dev={h_dev}, LB={h_lb}, elig={hist.get('eligibility', 'historical')})"
                )
            if type(sp_lineage.get('replay_gap')) in (int, float) and math.isfinite(sp_lineage['replay_gap']):
                parts.append(f"replay_gap={sp_lineage['replay_gap']:+.6f}")
            if sp_lineage.get('eligibility_note'):
                parts.append(f"note={str(sp_lineage['eligibility_note']).replace(chr(10), ' ')[:140]}")
            lineage_lines = [f"> **Startpoint Lineage**: {' | '.join(parts)}", '']
    header = [
        '# Shared Progress Board (BOARD.md)',
        '',
        health_line,
        '',
        *lineage_lines,
        '| candidate | line | status | local_dev | real_LB | summary | workspace |',
        '|---|---|---|---:|---:|---|---|',
    ]
    all_rows = [t0_row] + pinned_rows + recent_rows
    body_lines = header + [f'| {" | ".join(r)} |' for r in all_rows]
    f_elites = health.get('family_elites') or []
    if len(f_elites) >= 2:
        body_lines += [
            '',
            '## Per-Family / Complementary Elites',
            '| family | candidate | local_dev | diversity_vs_best | artifact |',
            '|---|---|---:|---|---|',
        ]
        for fe in f_elites:
            body_lines.append(
                f"| {fe['family']} | {fe['id']} | {fe['local_dev']:.6f} | {fe['diversity']} | {fe['artifact']} |"
            )
    return '\n'.join(body_lines) + '\n'


def update_research_capacity(controller):
    now=min(time.time(),controller.research_deadline())
    meter=controller.state.setdefault('research_capacity',{'last_epoch':controller.config['started_epoch'],
        'occupied':0,'slot_seconds':0,'idle_slot_seconds':0})
    elapsed=max(0,now-meter['last_epoch']);capacity=controller.config['max_executors']
    meter['slot_seconds']+=capacity*elapsed
    meter['idle_slot_seconds']+=max(0,capacity-meter['occupied'])*elapsed
    meter.update(last_epoch=now,occupied=sum(e['status'] in ('pending','running','evaluating') for e in controller.state['tasks'].values()))
    meter['idle_slot_fraction']=meter['idle_slot_seconds']/meter['slot_seconds'] if meter['slot_seconds'] else None
    meter['scope']='Controller research slots: pending/running/evaluating; GPU utilization is separate'
    with controller.budget.lock:
        controller.budget.data['research_capacity']=dict(meter)


def refresh_gpu_budget(controller, *, force=False):
    if controller.config['budget'].get('gpu_seconds'):
        path=controller.root/'control/GPU_BUDGET.json'
        sig=(path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None
        last_sig=getattr(controller, '_last_gpu_budget_sig', object())
        last_save=getattr(controller, '_last_gpu_budget_save', 0.0)
        if sig != last_sig and (force or (time.time() - last_save >= 15.0)):
            ledger=read_json(path) if path.exists() else {}
            jobs=list(ledger.get('jobs',{}).values())
            with controller.budget.lock:
                controller.budget.data.update(gpu_seconds=None if jobs else 0,
                    gpu_job_wall_seconds=sum(job.get('charged_seconds',0) for job in jobs),
                    gpu_job_reserved_seconds=sum(job.get('reserved_seconds',0) for job in jobs),
                    gpu_job_wall_by_line={owner:{'charged_seconds':sum(j.get('charged_seconds',0) for j in jobs if j.get('owner')==owner),
                        'reserved_seconds':sum(j.get('reserved_seconds',0) for j in jobs if j.get('owner')==owner)}
                        for owner in {j.get('owner') for j in jobs}})
            controller.budget.save()
            controller._last_gpu_budget_sig = sig
            controller._last_gpu_budget_save = time.time()
