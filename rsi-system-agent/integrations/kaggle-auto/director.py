"""Task-local S/I/D state machine.

The Controller runs the event loop, applies decisions, and owns recovery,
closeout and the final selection.
"""

import argparse
import copy
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import traceback
import uuid

from rsi_agent import (
    director_artifacts,
    director_context,
    director_evaluation,
    director_help,
    director_inputs,
    director_native,
    director_ranking,
    director_research,
    director_turns,
    director_views,
    director_workers,
)
from rsi_agent.director_artifacts import (
    LARGE_WORKSPACE_FILE_BYTES,
    _EXCLUDED_BUNDLE_NAMES,
    _bundle_dir_sha256,
    _bundle_dir_stat_sig,
    _bundle_zip_sha256,
    _delivery_artifact_info,
    _file_sha256_full,
    _file_sha256_prefix,
    _freeze_bundle_dir_to_zip,
    _is_frozen_readonly,
    _zip_find_member_by_sha256,
    freeze_candidate,
    freeze_file,
    snapshot,
)
from rsi_agent.bridge import process_identity, read_json, write_json
from rsi_agent.director_budget import ModelBudget
from rsi_agent.director_evaluation import RETURN_FIELDS
from rsi_agent.director_inputs import HERE, ROLE_VERSION, bind_startpoint, git_version, positive, validate
from rsi_agent.director_native import _host_python, host_cli_command, stop_owned
from rsi_agent.director_outcomes import TERMINAL, failure, outcome_tags
from rsi_agent.director_turns import (
    DEFAULT_DIRECTOR_COMPACTION_LOOP_LIMIT,
    DEFAULT_DIRECTOR_SESSION_MAX_INPUT_TOKENS,
    DEFAULT_DIRECTOR_SESSION_MAX_TURNS,
    DEFAULT_DIRECTOR_SESSION_MAX_WINDOW_FRACTION,
    _find_codex_rollout_file,
    _inspect_codex_rollout,
    _is_codex_compaction_error,
    _live_codex_session_id,
)
from rsi_agent.director_workers import TASK_FIELDS
from rsi_agent.plugins.plugin_api import PluginManager
from rsi_agent.plugins.transport_recovery import (
    classify_interruption as native_recovery_reason,
    defer_transport_retry,
    native_retry_session,
    native_session,
)


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'LOCK').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('This run already has an active controller') from None
        yield


class Controller:
    def __init__(self, root, config=None, resume=False, budget_parent=None):
        self.root = Path(root).resolve()
        self.processes = {}
        self.async_research_processes = {}
        self._orient_calls_cache = {}
        self.stop_requested = False
        self.gateway_port = None
        self.last_live_publish = 0
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / 'CONFIG.json'
        if resume:
            self.config = read_json(path)
            if config is not None:
                original = dict(self.config)
                original.pop('started_epoch')
                if original != bind_startpoint(config):
                    raise ValueError('Resume configuration changed; the original deadline and conditions remain binding')
            self.plugins = PluginManager.from_config(self.config)
            self.state = read_json(self.root / 'STATE.json')
            self.check_implementation()
            if (self.state.get('status') == 'stopped'
                    and time.time() < float((self.config.get('budget') or {}).get('deadline_epoch', 0) or 0)):
                prev_sel = self.state.pop('selection', None)
                if isinstance(prev_sel, dict) and prev_sel.get('task_id') and prev_sel.get('source'):
                    fallback_saved = {
                        'task_id': prev_sel['task_id'],
                        'candidate_id': prev_sel.get('candidate_id') or prev_sel['task_id'],
                        'path': prev_sel.get('path') or prev_sel['source'],
                        'source': prev_sel['source'],
                        'evaluation': prev_sel.get('evaluation') or {},
                        'saved_epoch': prev_sel.get('locked_epoch') or time.time(),
                    }
                    if prev_sel.get('delivery_source'):
                        fallback_saved['delivery_source'] = prev_sel['delivery_source']
                    if prev_sel.get('delivery_validation'):
                        fallback_saved['delivery_validation'] = prev_sel['delivery_validation']
                    self.state['saved_selection'] = fallback_saved
                self.state['status'] = 'running'
                self.state.pop('reason', None)
                self.state.pop('ended_epoch', None)
                self.state['revision'] = int(self.state.get('revision', 0)) + 1
                res_p = self.root / 'RESULT.json'
                if res_p.is_file():
                    res_p.unlink()
                cost_p = self.root / 'COST.json'
                if cost_p.is_file():
                    cost_d = read_json(cost_p)
                    if isinstance(cost_d, dict) and 'closed_epoch' in cost_d:
                        cost_d.pop('closed_epoch', None)
                        write_json(cost_p, cost_d)
                self.event('resume.reopened_stopped', {'epoch': time.time(), 'preserved_selection': bool(prev_sel)})
                self.save()
            if self.state.get('status') == 'running' and (self.root / 'STOP').exists():
                (self.root / 'STOP').unlink()
                self.event('resume.cleared_stop', {'epoch': time.time()})
        else:
            if path.exists():
                raise ValueError('Existing run requires --resume; do not overwrite results')
            self.config = dict(validate(bind_startpoint(config)), started_epoch=time.time())
            self.plugins = PluginManager.from_config(self.config)
            if self.config['backend'] == 'native':
                director_inputs.validate_native_bindings(self)
            self.state = {'schema_version': 1, 'status': 'running', 'tasks': {}, 'decisions': {},
                          'director': None, 'revision': 0, 'last_director_revision': -1,
                          'director_invocations': 0, 'director_history': {}, 'phase': 'research'}
            write_json(path, self.config)
            self.prepare_inputs()
            self.save()
        self.budget = ModelBudget(self.root, self.config, parent=budget_parent)
        self.state.setdefault('candidates', [])
        if not resume:
            self.register_baselines()
        for tid, entry in self.state['tasks'].items():
            self.budget.owner_limits[tid] = entry['task']['budget']
            if entry.get('deadline_epoch'):self.budget.owner_deadlines[tid]=entry['deadline_epoch']
            self.budget.owner_workspaces[tid]=entry['workspace']
        self.plugins.dispatch_hook('on_init', self, resume)
        (self.root / 'live').mkdir(exist_ok=True)
        self.refresh_shared_board()
        self.publish_live(force=True)

    _mid_public_score_map = director_ranking._mid_public_score_map
    _candidate_public_score = director_ranking._candidate_public_score
    _submission_filename = director_ranking._submission_filename
    _is_kernels_only_competition = director_ranking._is_kernels_only_competition
    _resolve_startpoint_baseline_paths = director_ranking._resolve_startpoint_baseline_paths
    _mid_ledger_receipts = director_ranking._mid_ledger_receipts
    _t0_public_score = director_ranking._t0_public_score
    _competition_t0_record = director_ranking._competition_t0_record
    _all_candidate_records = director_ranking._all_candidate_records
    _resolve_candidate_lb = director_ranking._resolve_candidate_lb
    _marginal_gain = director_ranking._marginal_gain
    rank_candidates = director_ranking.rank_candidates
    _resolve_final_delivery_for_selection = director_ranking._resolve_final_delivery_for_selection

    _board_path = director_views._board_path
    _candidate_diversity_vs_best = director_views._candidate_diversity_vs_best
    _exploration_health = director_views._exploration_health
    _mid_timing_facts = director_views._mid_timing_facts
    _task_granularity_stats = director_views._task_granularity_stats
    _gpu_idle_stats = director_views._gpu_idle_stats

    task_feedback = director_context.task_feedback
    method_entries = director_context.method_entries
    _install_native_skills = director_context._install_native_skills
    _collect_prior_findings_docs = director_context._collect_prior_findings_docs
    _ensure_orientation_skeleton = director_context._ensure_orientation_skeleton
    _append_orientation_env_facts = director_context._append_orientation_env_facts
    _director_notes_markdown = director_context._director_notes_markdown
    _record_director_notes_delta = director_context._record_director_notes_delta
    _render_competition_prompt = director_context._render_competition_prompt
    research_progress = director_context.research_progress
    compact_return = director_context.compact_return
    budget_context = director_context.budget_context

    ensure_competition_t0_baseline = director_inputs.ensure_competition_t0_baseline
    register_baselines = director_inputs.register_baselines
    prepare_inputs = director_inputs.prepare_inputs
    check_implementation = director_inputs.check_implementation

    _research_store_dir = director_research._research_store_dir
    _collect_handoff_cards = director_research._collect_handoff_cards
    _research_context_hint = director_research._research_context_hint
    _collect_linked_research_briefs = director_research._collect_linked_research_briefs
    _research_archive_summary = director_research._research_archive_summary
    _validate_research_requests = director_research._validate_research_requests
    _start_async_research_process = director_research._start_async_research_process
    _queue_async_research = director_research._queue_async_research

    _director_session_reuse_enabled = director_turns._director_session_reuse_enabled
    _director_session_token_limit = director_turns._director_session_token_limit
    _director_rotation_reason = director_turns._director_rotation_reason
    _collect_director_session_telemetry = director_turns._collect_director_session_telemetry
    _director_compaction_loop_check = director_turns._director_compaction_loop_check
    start_director = director_turns.start_director
    queue_director_transport = director_turns.queue_director_transport
    resume_director = director_turns.resume_director
    director_review_due = director_turns.director_review_due
    review_idle_director = director_turns.review_idle_director

    _effective_model_cfg = director_native._effective_model_cfg
    _resolve_model_cfg = director_native._resolve_model_cfg
    _record_subscription_usage = director_native._record_subscription_usage
    _handle_subscription_quota = director_native._handle_subscription_quota
    role_mcp_config = director_native.role_mcp_config
    start = director_native.start

    default_gpu_workspace_root = director_workers.default_gpu_workspace_root
    shared_cache_root = director_workers.shared_cache_root
    _archive_children_counts = director_workers._archive_children_counts
    dispatch = director_workers.dispatch
    start_pending = director_workers.start_pending
    _scan_partial_workspace_files = staticmethod(director_workers._scan_partial_workspace_files)
    _task_wrap_up_reserve_seconds = director_workers._task_wrap_up_reserve_seconds
    _enter_task_wrap_up = director_workers._enter_task_wrap_up
    close_gpu_jobs = director_workers.close_gpu_jobs

    collect_return = director_evaluation.collect_return
    start_evaluation = director_evaluation.start_evaluation
    collect_evaluation = director_evaluation.collect_evaluation
    _check_early_stop = director_evaluation._check_early_stop
    finish_return = director_evaluation.finish_return
    evaluate_final_once = director_evaluation.evaluate_final_once

    record_blocked_help_request = director_help.record_blocked_help_request
    sync_help_requests = director_help.sync_help_requests
    mark_help_requests_resumed = director_help.mark_help_requests_resumed
    director_help_context = director_help.director_help_context

    def _primary_score(self, result):
        return director_ranking.primary_score(self.config, result)

    def refresh_shared_board(self):
        live = self.root / 'live'
        board_dir = live / 'board'
        board_dir.mkdir(parents=True, exist_ok=True)
        scores = self._mid_public_score_map()
        receipts = self._mid_ledger_receipts() if self._is_competition() else []
        ranking = self.rank_candidates(scores=scores, ledger_receipts=receipts)
        # Keep saved_selection synchronized on every board refresh (including MID feedback arrivals)
        # without requiring any L2 edits to plugins/mid_publisher.py.
        self.sync_best_saved_selection(ranking=ranking)
        health = self._exploration_health(scores=scores, ranking=ranking)
        t0_lb, _, _, _ = self._t0_public_score(scores=scores, ledger_receipts=receipts)
        plugin = self.plugins.get('diagnostics') or self.plugins.get('hard_gates')
        diagnostics = plugin.summary(self, ranking=ranking) if hasattr(plugin, 'summary') else None
        content = director_views.render_shared_board(
            config=self.config,
            state=self.state,
            startpoint=self.root / 'inputs/startpoint',
            ranking=ranking,
            health=health,
            t0_lb=t0_lb,
            diagnostics=diagnostics,
            timing=self._mid_timing_facts() if self._is_competition() else None,
            granularity=self._task_granularity_stats(),
            gpu_stats=self._gpu_idle_stats(),
            help_ctx=self.director_help_context(),
        )
        (board_dir / 'BOARD.md').write_text(content, encoding='utf-8')
        (live / 'BOARD.md').write_text(content, encoding='utf-8')

    def _is_competition(self):
        return self.config.get('profile') == 'competition'

    def _allow_readonly_symlinks(self):
        return bool(self.config.get('allow_readonly_symlinks', self._is_competition()))

    def _forbidden_symlink_roots(self):
        return list(self.config.get('forbidden_symlink_roots') or [])

    def _observe_idle_wait(self, *, active, waiting_for_closeout, director, now=None):
        """Record bounded passive observation of residual idle wait without forcing blind wakes."""
        now = time.time() if now is None else float(now)
        in_idle_wait = bool(
            waiting_for_closeout
            and not active
            and self.state['revision'] == self.state['last_director_revision']
        )
        if in_idle_wait:
            cur_rev = self.state['revision']
            if self.state.get('idle_wait_since_epoch') is None or self.state.get('idle_wait_revision') != cur_rev:
                ended = (director or {}).get('ended_epoch') if isinstance(director, dict) else None
                since = float(ended) if (type(ended) in (int, float) and math.isfinite(ended) and ended <= now) else now
                self.state['idle_wait_since_epoch'] = since
                self.state['idle_wait_revision'] = cur_rev
                self.save()
            return
        prev_since = self.state.get('idle_wait_since_epoch')
        if prev_since is not None:
            waited = round(max(0.0, now - float(prev_since)), 1)
            prev_rev = self.state.get('idle_wait_revision')
            exit_reason = (
                'closeout' if self.state.get('phase') == 'closeout'
                else 'revision_changed' if self.state['revision'] != self.state['last_director_revision']
                else 'active_work' if active
                else 'left_wait'
            )
            self.state.pop('idle_wait_since_epoch', None)
            self.state.pop('idle_wait_revision', None)
            self.event('director.idle_wait_observed', {
                'from_revision': prev_rev,
                'to_revision': self.state['revision'],
                'waited_seconds': waited,
                'exit_reason': exit_reason,
            })
            self.save()

    _artifact_cache = director_artifacts._artifact_cache
    _cached_file_sha256 = director_artifacts._cached_file_sha256
    _cached_delivery_artifact_info = director_artifacts._cached_delivery_artifact_info
    _cached_zip_find_member_by_sha256 = director_artifacts._cached_zip_find_member_by_sha256

    def save(self):
        director = self.state.get('director')
        if director and director.get('owner'):
            self.state['director_history'][director['owner']] = dict(director)
        write_json(self.root / 'STATE.json', self.state)
        if hasattr(self, 'budget'):
            self.publish_live(force=True)

    def publish_live(self, force=False):
        if not force and time.time() - self.last_live_publish < 2.0:
            return
        director_views.update_research_capacity(self)
        folder = self.root / 'live'
        folder.mkdir(exist_ok=True)
        live_payload = {'revision': self.state['revision'], 'phase': self.state['phase'],
            'status': self.state['status'],
            'candidates': [{'task_id': row['task_id'], 'candidate': row['return']['candidate'],
                'evaluation': row['return']['evaluation'],
                'delivery_validation':row['return'].get('delivery_validation')} for row in self.state.get('candidates', [])],
            'tasks': {tid: self.task_feedback(tid, e)
                for tid, e in self.state['tasks'].items()}, 'decisions': self.state['decisions'], 'generated_epoch': time.time()}
        self.plugins.dispatch_hook('on_publish_live', self, live_payload)
        write_json(folder / 'STATE.json', live_payload)
        write_json(folder / 'COST.json', {**self.budget_context(), 'view_only': True,
            'ledger_source': str(self.root / 'COST.json'), 'generated_epoch': time.time()})
        self.last_live_publish = time.time()
        director_views.refresh_gpu_budget(self, force=force)

    def poll_async_research(self):
        jobs = self.state.get('async_research_jobs')
        if not jobs:
            return
        changed, wake_director = director_research.poll_jobs(self, jobs)
        if changed:
            if wake_director and self.state.get('phase') == 'research':
                self.state['revision'] += 1
            self.save()

    def _mid_plugin(self):
        return self.plugins.get('mid_publisher')

    @property
    def mid_process(self):
        plugin = self._mid_plugin()
        return plugin.mid_process if plugin is not None else None

    @mid_process.setter
    def mid_process(self, value):
        plugin = self._mid_plugin()
        if plugin is not None:
            plugin.mid_process = value

    @property
    def next_mid_poll_epoch(self):
        plugin = self._mid_plugin()
        return plugin.next_mid_poll_epoch if plugin is not None else 0

    @next_mid_poll_epoch.setter
    def next_mid_poll_epoch(self, value):
        plugin = self._mid_plugin()
        if plugin is not None:
            plugin.next_mid_poll_epoch = value

    def _mid_enabled(self):
        plugin = self._mid_plugin()
        return plugin.enabled(self) if plugin is not None else False

    def _mid_feedback_summary(self):
        plugin = self._mid_plugin()
        return plugin.feedback_summary(self) if plugin is not None else None

    def mid_max_slots(self):
        plugin = self._mid_plugin()
        return plugin.max_slots(self) if plugin is not None else 0

    def _ensure_mid_quota(self):
        plugin = self._mid_plugin()
        return plugin.ensure_quota(self) if plugin is not None else {'status': 'disabled', 'max_mid': 0}

    def _enrich_mid_submit_spec(self, spec):
        """Validate optional `development_candidate` and auto-pair startpoint OOF for `t0-baseline`."""
        if not isinstance(spec, dict):
            return spec
        enriched = dict(spec)
        tid = enriched.get('task_id')
        sp_dir = (self.root / 'inputs' / 'startpoint').resolve()
        allowed_roots = [
            (self.root / 'candidates').resolve(),
            (self.root / 'evaluations').resolve(),
        ]
        if sp_dir.is_dir():
            allowed_roots.append(sp_dir)
        base_ws = sp_dir if (tid == 't0-baseline' and sp_dir.is_dir()) else None
        if isinstance(tid, str) and tid in self.state.get('tasks', {}):
            ws_raw = self.state['tasks'][tid].get('workspace')
            if isinstance(ws_raw, str) and ws_raw:
                base_ws = Path(ws_raw).resolve()
                allowed_roots.insert(0, base_ws)
        raw_dev = enriched.get('development_candidate')
        if isinstance(raw_dev, str) and raw_dev.strip():
            cand_p = Path(raw_dev.strip())
            if not cand_p.is_absolute() and base_ws is not None:
                cand_p = (base_ws / cand_p).resolve()
            else:
                cand_p = cand_p.resolve()
            if not cand_p.is_file() or not any(cand_p.is_relative_to(r) for r in allowed_roots):
                raise ValueError('mid_submit development_candidate must exist inside the task workspace or startpoint')
            enriched['development_candidate'] = str(cand_p)
        elif tid == 't0-baseline' and sp_dir.is_dir():
            sp_paths = self._resolve_startpoint_baseline_paths()
            if isinstance(sp_paths, dict) and sp_paths.get('kind') == 'direct_file':
                deliv_p = Path(sp_paths['delivery_path']).resolve()
                dev_p = Path(sp_paths['dev_file']).resolve()
                if not enriched.get('submission_csv') and deliv_p.is_file():
                    enriched['submission_csv'] = str(deliv_p)
                if dev_p.is_file() and dev_p != deliv_p:
                    enriched['development_candidate'] = str(dev_p)
        return enriched

    def queue_director_mid(self, spec):
        plugin = self._mid_plugin()
        if plugin is None:
            raise ValueError('mid_publisher plugin is disabled')
        return plugin.queue_director_mid(self, self._enrich_mid_submit_spec(spec))

    def poll_mid_publisher(self):
        plugin = self._mid_plugin()
        if plugin is not None:
            return plugin.poll(self)

    def event(self, name, value):
        with (self.root / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps({'epoch': time.time(), 'type': name, **value}, ensure_ascii=False) + '\n')

    def research_deadline(self):
        reserve = max(self.config.get('delivery_reserve_seconds', 0),
                      self.config.get('closeout', {}).get('seconds', 0) if self.config.get('condition') == 'D' else 0)
        return self.config['budget']['deadline_epoch'] - reserve

    def choose(self, tid, path, final=True, *, finish_status='completed', finish_reason=None):
        resolved_path = str(Path(path).resolve())
        saved = self.state.get('saved_selection')
        if isinstance(saved, dict) and saved.get('path') and resolved_path == str(Path(saved['path']).resolve()):
            saved_tid = saved['task_id']
            if tid == saved_tid or (isinstance(tid, str) and (tid.startswith(saved_tid + ':') or tid.startswith(saved_tid + '-'))):
                tid = saved.get('candidate_id') or saved_tid
                path = saved['source']
                resolved_path = str(Path(path).resolve())
        matches = []
        all_records = self._all_candidate_records()
        for record in all_records:
            cand = (record.get('return') or {}).get('candidate') or {}
            cand_paths = {str(Path(p).resolve()) for p in (cand.get('path'), cand.get('delivery_path'), cand.get('original_path')) if p}
            rec_id = record.get('id', '')
            archive_slug = rec_id.replace(':', '-') if ':' in rec_id else rec_id
            if resolved_path in cand_paths and tid in (record['task_id'], rec_id, archive_slug):
                matches.append((record['task_id'], rec_id or record['task_id'], record.get('source'), record['return']))
        matched_rec_id = None
        matched_source = None
        if matches:
            tid, matched_rec_id, matched_source, result = matches[-1]
            path = result['candidate']['path']
            resolved_path = str(Path(path).resolve())
        else:
            entry = self.state['tasks'].get(tid, {})
            result = entry.get('return', {})
            matched_rec_id = tid
        candidate = result.get('candidate')
        if result.get('status') not in ('completed', 'refuted') or not candidate or resolved_path != str(Path(candidate['path']).resolve()):
            available = [f"{r['task_id']} ({r['return']['candidate']['path']})"
                         for r in all_records
                         if r.get('return', {}).get('status') in ('completed', 'refuted') and (r['return'].get('candidate') or {}).get('path')]
            hint = '; available candidates: ' + ', '.join(available[:8]) if available else ''
            raise ValueError('Final selection must identify a completed or refuted returned candidate' + hint)
        delivery = result.get('delivery_validation', {})
        if self.config.get('delivery_validation') and delivery.get('valid') is not True:
            raise ValueError('Candidate has a development score but no qualified delivery: ' + delivery.get('reason', 'incomplete delivery'))
        if not final:
            if (saved and saved.get('task_id') == tid and saved.get('source') == str(path)):
                return
            target = self.root / 'checkpoints' / str(self.state['revision']) / Path(path).name
            if Path(path).is_dir():
                if target.exists():
                    shutil.rmtree(target)
                snapshot(path, target, allow_readonly_symlinks=self._allow_readonly_symlinks(),
                         forbidden_symlink_roots=self._forbidden_symlink_roots())
            else:
                freeze_file(path, target, run_root=self.root)
            self.state['saved_selection'] = {'task_id': tid, 'candidate_id': matched_rec_id, 'path': str(target), 'source': str(path),
                'evaluation': result['evaluation'], 'saved_epoch': time.time()}
            if self.config.get('delivery_validation'):
                self.state['saved_selection'].update(delivery_source=candidate['delivery_path'], delivery_validation=delivery)
            self.state['revision'] += 1
            self.save()
            return
        selected_path, zip_member_override, lb_info = self._resolve_final_delivery_for_selection(
            tid, matched_rec_id, matched_source, result, candidate, path
        )
        if self.state.get('selection'):
            if self.state['selection']['task_id'] != tid or self.state['selection']['source'] != str(path):
                raise ValueError('Final candidate is already locked')
            self.finish(finish_status, finish_reason)
            return
        target = director_artifacts.freeze_selection(
            self.root, selected_path,
            zip_member_override=zip_member_override,
            scored_sha256=lb_info.get('scored_sha256') if isinstance(lb_info, dict) else None,
            is_competition=self._is_competition(),
            allow_readonly_symlinks=self._allow_readonly_symlinks(),
            forbidden_symlink_roots=self._forbidden_symlink_roots(),
        )
        self.state['selection'] = {'task_id': tid, 'path': str(target), 'source': str(path),
                                   'locked_epoch': time.time(), 'evaluation': result['evaluation']}
        if matched_rec_id:
            self.state['selection']['candidate_id'] = matched_rec_id
        if self.config.get('delivery_validation'):
            self.state['selection'].update(delivery_source=selected_path, delivery_validation=delivery)
        if zip_member_override:
            self.state['selection']['scored_zip_member'] = zip_member_override
        if isinstance(lb_info, dict) and lb_info.get('scored_sha256'):
            self.state['selection']['scored_file'] = lb_info.get('scored_file')
            self.state['selection']['scored_sha256'] = lb_info.get('scored_sha256')
        self.finish(finish_status, finish_reason)

    def _saved_selection_matches_row(self, saved, row):
        if not isinstance(saved, dict) or not isinstance(row, dict):
            return False
        saved_cid = saved.get('candidate_id')
        row_cid = row.get('id')
        if saved_cid and row_cid and saved_cid == row_cid:
            return True
        saved_tid = saved.get('task_id')
        if saved_tid and saved_tid == row.get('task_id'):
            cand = (row.get('return') or {}).get('candidate') or {}
            cand_paths = set()
            for p in (cand.get('path'), cand.get('delivery_path'), cand.get('original_path')):
                if p:
                    try:
                        cand_paths.add(str(Path(p).resolve()))
                    except OSError:
                        cand_paths.add(str(p))
            for sp in (saved.get('source'), saved.get('path'), saved.get('delivery_source')):
                if sp:
                    try:
                        if str(Path(sp).resolve()) in cand_paths:
                            return True
                    except OSError:
                        if str(sp) in cand_paths:
                            return True
            if not saved_cid:
                return True
        return False

    def sync_best_saved_selection(self, ranking=None):
        """Quietly refresh `saved_selection` to the top ranked eligible candidate without bumping revision."""
        if self.state.get('selection') or self.state.get('status') != 'running':
            return False
        if not (self.config.get('evaluation') or self.config.get('selection') or self._is_competition()):
            return False
        if ranking is None:
            ranking = self.rank_candidates()
        eligible = ranking['eligible']
        if not eligible:
            return False
        top = eligible[0]
        saved = self.state.get('saved_selection')
        saved_row = next((r for r in eligible if self._saved_selection_matches_row(saved, r)), None) if saved else None
        mg_key = (self.config.get('selection') or {}).get('marginal_gain_key')
        if saved and saved_row is not None and not director_ranking.candidate_outranks(
            top, saved_row,
            mode=ranking['mode'],
            is_competition=self._is_competition(),
            mg_key=mg_key,
            lb_tie_break=ranking.get('lb_tie_break'),
        ):
            return False
        result = top['return']
        cand = (result or {}).get('candidate') or {}
        src_path = cand.get('path')
        if not src_path or not Path(src_path).exists():
            return False
        tid = top['task_id']
        rec_id = top['id'] or tid
        if saved and saved.get('candidate_id') == rec_id and saved.get('source') == str(src_path):
            return False
        try:
            target = self.root / 'checkpoints' / f"auto-{self.state['revision']}" / Path(src_path).name
            if Path(src_path).is_dir():
                if target.exists():
                    shutil.rmtree(target)
                snapshot(src_path, target, allow_readonly_symlinks=self._allow_readonly_symlinks(),
                         forbidden_symlink_roots=self._forbidden_symlink_roots())
            else:
                freeze_file(src_path, target, run_root=self.root)
        except (OSError, ValueError):
            return False
        new_saved = {
            'task_id': tid,
            'candidate_id': rec_id,
            'path': str(target),
            'source': str(src_path),
            'evaluation': result.get('evaluation') or {},
            'saved_epoch': time.time(),
            'auto_synced': True,
            'public_score': top.get('public_score'),
            'dev_score': top.get('dev_score'),
        }
        if self.config.get('delivery_validation'):
            new_saved.update(
                delivery_source=cand.get('delivery_path'),
                delivery_validation=result.get('delivery_validation') or {},
            )
        self.state['saved_selection'] = new_saved
        self.save()
        self.event('selection.saved_synced', {
            'task_id': tid,
            'candidate_id': rec_id,
            'public_score': top.get('public_score'),
            'dev_score': top.get('dev_score'),
        })
        return True

    def promote_saved_selection(self, *, allow_stopped=False, finish_status='completed', finish_reason=None):
        if self.state.get('selection') or self.state['status'] != 'running':
            return False
        if not allow_stopped and (self.stop_requested or (self.root / 'STOP').exists()):
            return False
        saved = self.state.get('saved_selection')
        use_ranking = bool(self.config.get('evaluation') or self.config.get('selection') or self._is_competition())
        if use_ranking:
            ranking = self.rank_candidates()
            eligible = ranking['eligible']
            saved_row = next((r for r in eligible if self._saved_selection_matches_row(saved, r)), None) if saved else None
            mg_key = (self.config.get('selection') or {}).get('marginal_gain_key')
            # If the current eligible pool contains a candidate strictly outranking saved_selection,
            # rank & promote via unified choose_best() instead of blindly restoring a stale checkpoint.
            if eligible:
                top = eligible[0]
                outranked = (saved_row is None) or director_ranking.candidate_outranks(
                    top, saved_row,
                    mode=ranking['mode'],
                    is_competition=self._is_competition(),
                    mg_key=mg_key,
                    lb_tie_break=ranking.get('lb_tie_break'),
                )
                if outranked:
                    if self.choose_best(finish_status=finish_status, finish_reason=finish_reason):
                        return True
                    # Fall through to saved_selection only if every eligible top candidate failed pre-lock.
            if saved:
                if eligible:
                    self.state['selection_audit'] = director_ranking.selection_audit(ranking)
                try:
                    self.choose(
                        saved.get('candidate_id') or saved['task_id'],
                        saved['source'],
                        final=True,
                        finish_status=finish_status,
                        finish_reason=finish_reason,
                    )
                    return True
                except (OSError, ValueError, KeyError, TypeError):
                    if self.state.get('selection'):
                        raise
            if self.config.get('evaluation') and self.config.get('delivery_validation'):
                return self.choose_best(finish_status=finish_status, finish_reason=finish_reason)
            return False
        if saved:
            try:
                self.choose(
                    saved.get('candidate_id') or saved['task_id'],
                    saved['source'],
                    final=True,
                    finish_status=finish_status,
                    finish_reason=finish_reason,
                )
                return True
            except (OSError, ValueError, KeyError, TypeError):
                if self.state.get('selection'):
                    raise
        return False

    def choose_best(self, *, finish_status='completed', finish_reason=None):
        ranking = self.rank_candidates()
        eligible = ranking['eligible']
        if self.config.get('evaluation') or self.config.get('selection') or self.config['condition'] == 'I':
            self.state['selection_audit'] = director_ranking.selection_audit(ranking)
        queue = list(eligible[:3])
        baseline = next((row for row in eligible if row.get('source') == 'host_qualified_startpoint'), None)
        if baseline and baseline not in queue:
            queue.append(baseline)
        audit = self.state.setdefault('selection_audit', {})
        audit.update(attempted=[], fallback_rejections=[])
        for row in queue:
            tid = row['task_id']
            rec_id = row['id']
            result = row['return']
            audit['attempted'].append(tid)
            try:
                self.choose(rec_id or tid, result['candidate']['path'], finish_status=finish_status, finish_reason=finish_reason)
                return True
            except (OSError, ValueError) as error:
                # Final/private evaluation is never a reason to try another
                # candidate. Only pre-lock delivery failures may fall through.
                if self.state.get('selection'):
                    raise
                audit['fallback_rejections'].append({'task_id': tid, 'candidate_id': rec_id, 'reason': str(error)})
                self.event('selection.delivery_unavailable', audit['fallback_rejections'][-1])
        return False

    def apply_decision(self, decision):
        if not isinstance(decision, dict) or not {'id', 'action', 'reason', 'evidence_refs', 'based_on_revision'} <= decision.keys():
            raise ValueError('Incomplete Director decision')
        if not isinstance(decision['id'], str) or not decision['id'] or not isinstance(decision['reason'], str) or not isinstance(decision['evidence_refs'], list):
            raise ValueError('Invalid Director decision metadata')
        prior = self.state['decisions'].get(decision['id'])
        if prior:
            if prior != decision:
                raise ValueError('Decision id already identifies different work')
            return
        if type(decision['based_on_revision']) is not int or decision['based_on_revision'] != self.state['revision']:
            raise ValueError('Stale Director decision: feedback revision changed')
        action = decision['action']
        directions=decision.get('directions')
        if directions is not None:
            if not isinstance(directions, list):
                raise ValueError('Direction inventory must be a list')
            if directions:
                if any(not isinstance(row, dict) or not {'id','hypothesis','expected_gain','estimated_cost','evidence_refs'} <= row.keys() for row in directions):
                    raise ValueError('Direction inventory needs its hypothesis, expected gain, cost and evidence')
                self.state.setdefault('direction_pool',[]).append({'decision_id':decision['id'],'directions':copy.deepcopy(directions)})
        if action == 'dispatch':
            tasks = decision.get('tasks')
            if not isinstance(tasks, list) or not tasks or any(not isinstance(t, dict) for t in tasks):
                raise ValueError('Dispatch requires a non-empty tasks list')
        elif action == 'stop':
            task_ids = decision.get('task_ids')
            if not isinstance(task_ids, list) or not task_ids or any(not isinstance(tid, str) or tid not in self.state['tasks'] for tid in task_ids):
                raise ValueError('Stop requires known task_ids')
        elif action in ('finish', 'checkpoint'):
            chosen = decision.get('candidate')
            if chosen is not None and (not isinstance(chosen, dict) or not isinstance(chosen.get('task_id'), str) or not isinstance(chosen.get('path'), str)):
                raise ValueError('Selected candidate requires task_id and path')
        if self.config['backend']=='native' and self.config['condition']=='D' and self.state['phase']=='research':
            if action=='dispatch' and not self.state.get('direction_pool') and not self._is_competition():
                raise ValueError('Record the opening direction inventory before dispatch; no particular method or count is prescribed')
            if action=='dispatch' and any(not t.get('line_id') for t in decision['tasks']):
                raise ValueError('Identify each hypothesis line with a stable line_id, including later handoffs')
            occupied=sum(e['status'] in ('pending','running','evaluating') for e in self.state['tasks'].values())
            if action=='wait' and occupied<self.config['max_executors'] and not decision.get('idle_rationale'):
                raise ValueError('Explain why no worthwhile direction should occupy the available research slot')
        if self.state['phase'] == 'closeout':
            evaluating = any(e['status'] == 'evaluating' for e in self.state['tasks'].values())
            if action not in (('finish', 'stop', 'wait') if evaluating else ('finish', 'stop')):
                raise ValueError('Closeout requires finish or stopping existing work; no new research')
        validated_research_reqs = self._validate_research_requests(decision)
        if decision.get('mid_submit') is not None:
            decision = dict(decision)
            decision['mid_submit'] = self._enrich_mid_submit_spec(decision['mid_submit'])
        self.plugins.dispatch_hook('on_validate_decision', self, decision)
        admission_revision = self.state['revision']
        admission_budget = self.budget_context()
        self._record_director_notes_delta(decision)
        if action == 'dispatch':
            dec_dr_ids = re.findall(r'\bdr-\d{8}-\d{6}-[a-f0-9]+\b', ' '.join(str(x) for x in (decision.get('evidence_refs') or [])))
            for task in decision['tasks']:
                self.dispatch(task)
                if task['id'] in self.state['tasks']:
                    task_dr_ids = re.findall(
                        r'\bdr-\d{8}-\d{6}-[a-f0-9]+\b',
                        f"{task.get('question', '')} {task.get('hypothesis', '')}",
                    )
                    linked_ids = list(dict.fromkeys([*task_dr_ids, *dec_dr_ids]))
                    if linked_ids:
                        self.state['tasks'][task['id']]['research_refs'] = linked_ids[:3]
        elif action == 'stop':
            for tid in decision['task_ids']:
                entry = self.state['tasks'][tid]
                if entry['status'] == 'evaluating':
                    entry['stop_requested'] = True
                    operation = entry['evaluation']
                    stop_owned(operation, self.processes.get(operation['owner']))
                    self.collect_evaluation(tid, entry)
                elif entry['status'] == 'running':
                    stop_owned(entry, self.processes.get(entry.get('owner')))
                    self.collect_return(tid, entry, 'Director stopped this line')
                elif entry['status'] == 'pending':
                    entry['stop_requested']=True
                    self.finish_return(tid,entry,failure(tid,'Director stopped this line'))
        elif action in ('finish', 'checkpoint'):
            chosen = decision.get('candidate')
            if chosen:
                final = action == 'finish' and not (
                    self.config.get('research_stop_policy') == 'fixed-deadline' and
                    self.state['phase'] == 'research' and time.time() < self.research_deadline())
                before=self.state['revision']
                override_done = False
                if final and self._is_competition():
                    rk_fin = self.rank_candidates()
                    el_fin = rk_fin.get('eligible') or []
                    chosen_row = next(
                        (r for r in el_fin if r['id'] == chosen['task_id'] or r['task_id'] == chosen['task_id']),
                        None,
                    )
                    mg_key_fin = (self.config.get('selection') or {}).get('marginal_gain_key')
                    if (
                        chosen_row is not None
                        and chosen_row.get('local_ruler_contradicted')
                        and el_fin
                        and director_ranking.candidate_outranks(
                            el_fin[0], chosen_row,
                            mode=rk_fin['mode'],
                            is_competition=True,
                            mg_key=mg_key_fin,
                            lb_tie_break=rk_fin.get('lb_tie_break'),
                        )
                    ):
                        if self.choose_best():
                            self.event('selection.conservative_override', {
                                'requested_task_id': chosen['task_id'],
                                'selected_task_id': el_fin[0]['task_id'],
                                'selected_id': el_fin[0]['id'],
                                'reason': chosen_row.get('local_ruler_contradiction_reason'),
                            })
                            override_done = True
                if not override_done:
                    self.choose(chosen['task_id'], chosen['path'], final=final)
                if (not final and self.state['revision']==before and
                        not any(e['status'] in ('pending','running','evaluating') for e in self.state['tasks'].values()) and
                        not decision.get('idle_rationale')):
                    raise ValueError('Candidate already saved; dispatch further work or wait with an explicit idle_rationale instead of repeating finish')
            else:
                if (self.config.get('research_stop_policy')=='fixed-deadline' and
                        self.state['phase']=='research' and time.time()<self.research_deadline()):
                    raise ValueError('The fixed research window remains open; preserve a candidate or explain idle capacity rather than ending without one')
                self.finish('failed', 'Director finished without a valid candidate')
        elif action == 'wait':
            self.sync_best_saved_selection()
        else:
            raise ValueError('Unknown Director action')
        self.plugins.dispatch_hook('on_apply_decision', self, decision)
        if validated_research_reqs:
            self._queue_async_research(validated_research_reqs, decision['id'])
        self.state['decisions'][decision['id']] = decision
        self.save()
        self.event('decision', {'decision': decision, 'admission_revision': admission_revision,
                               'admission_budget': admission_budget})

    def finish(self, status, reason=None):
        self.state.update(status=status, reason=reason)
        self.save()
        value = {'engine_protocol_version': 1, 'status': status, 'backend': self.config['backend'],
                 'real_minimal_loop_verified': False, 'selection': self.state.get('selection'),
                 'cost_path': str(self.root / 'COST.json')}
        value['research_process']={'directions':self.state.get('direction_pool',[]),
            'capacity':self.state.get('research_capacity',{}),
            'lines':[{'line_id':e['task'].get('line_id',tid),'task_id':tid,'status':e['status'],
                      'hypothesis':e['task']['hypothesis'],'return_path':str(self.root/'tasks'/tid/'RETURN.json')}
                     for tid,e in self.state['tasks'].items()]}
        if self.state.get('selection'):
            sel_path = Path(self.state['selection']['path'])
            value['candidate'] = {
                'type': 'directory' if sel_path.is_dir() else 'file',
                'path': str(sel_path.relative_to(self.root)),
                'validation': self.state['selection']['evaluation'],
            }
            value['platform_delivery_verified'] = False
            evaluation = self.state['selection']['evaluation']
            receipt_path = evaluation.get('config', {}).get('receipt')
            manifest = self.root / 'inputs/STARTPOINT.json'
            if receipt_path and manifest.exists():
                gains = subprocess.run(
                    host_cli_command(
                        self.config['native']['host_source'],
                        'candidate-gains',
                        '--receipt', str(receipt_path),
                        '--manifest', str(manifest),
                        host_python=_host_python(self.config),
                    ),
                    check=True,
                    capture_output=True,
                    text=True,
                )
                value['gains'] = json.loads(gains.stdout)
        if reason:
            value['error'] = {'code': reason}
        value.update(outcome_tags(value,controller_reason=reason))
        value['tag_source']='SYSTEM_PROBE'
        if reason!='User stop requested':
            value.update(outcome_group='CONTROL',reason_code='CTRL_RUN_'+status.upper(),usable_for_u=False)
        value['outcome_scope']='Run termination only; U trace eligibility is recorded per task return.'
        zoo_export_dir = self.config.get('zoo_export_path')
        if zoo_export_dir:
            try:
                from rsi_agent.model_zoo import export_run_to_zoo
                sel_cfg = self.config.get('selection') or {}
                value['zoo_export'] = export_run_to_zoo(
                    self.root, zoo_export_dir,
                    metric_mode=sel_cfg.get('mode'),
                    metric_name=sel_cfg.get('metric'),
                    require_delivery=bool(self.config.get('delivery_validation')),
                )
            except Exception as error:
                value['zoo_export'] = {'status': 'failed', 'error': str(error)[:240]}
        comp_repo_dir = self.config.get('competition_repo_path')
        if comp_repo_dir:
            try:
                from rsi_agent.comp_repo import export_run_to_repo
                value['competition_repo_commits'] = export_run_to_repo(
                    self.root, comp_repo_dir, zoo_dir=zoo_export_dir,
                )
            except Exception as error:
                value['competition_repo_commits'] = {'status': 'failed', 'error': str(error)[:240]}
        write_json(self.root / 'RESULT.json', value)

    def recover(self):
        self.check_implementation()
        if self.state['status'] != 'running':
            return
        for tid, entry in self.state['tasks'].items():
            if entry['status'] == 'evaluating':
                operation = entry['evaluation']
                own = self.processes.get(operation['owner'])
                if own and own.poll() is None:
                    continue
                if process_identity(operation['pid']) == operation['process_identity']:
                    raise ValueError('Original candidate evaluation is still alive')
                self.collect_evaluation(tid, entry)
            if entry['status'] == 'running':
                if process_identity(entry.get('pid', -1)) == entry.get('process_identity') and entry.get('process_identity'):
                    raise ValueError('Original owned process is still alive; stop it before resuming')
                has_exit = Path(entry['output']).exists() or bool(entry.get('evidence') and (Path(entry['evidence']) / 'EXIT.json').exists())
                self.collect_return(tid, entry, None if has_exit else 'Interrupted; explicit redispatch needs a new task id')
        director = self.state.get('director')
        if director and director.get('status') == 'starting':
            director['status'] = 'interrupted'
            director['reason'] = 'Controller recovery: director interrupted before process launch'
            self.state['director_session'] = None
            self.state['last_director_revision'] = -1
            self.save()
        elif director and director.get('status') == 'running':
            if process_identity(director.get('pid', -1)) == director.get('process_identity') and director.get('process_identity'):
                raise ValueError('Original Director process is still alive')
            exit_path = Path(director['evidence']) / 'EXIT.json' if director.get('evidence') else None
            exit_failed = exit_path is not None and exit_path.exists() and read_json(exit_path).get('exit_code') != 0
            if (exit_failed and native_recovery_reason(director['evidence']) == 'provider_transport'
                    and self.queue_director_transport(director)):
                return
            if not exit_failed and Path(director['output']).exists():
                try:
                    self.apply_decision(read_json(director['output']))
                except ValueError as error:
                    self.reject_decision(str(error))
                director['status'] = 'completed'
            else:
                director['status'] = 'interrupted'
                director['reason'] = 'Controller recovery: preserve partial native records'
                self.state['director_session'] = None
                self.state['last_director_revision'] = -1
            self.save()

    def reject_decision(self, reason):
        self.state['last_rejection'] = {'reason': reason, 'revision': self.state['revision'], 'phase': self.state['phase'], 'epoch': time.time()}
        self.event('decision.rejected', self.state['last_rejection'])
        self.state['last_director_revision'] = -1
        self.save()

    def interrupt_director(self, reason):
        entry = self.state.get('director')
        if not entry or entry.get('status') not in ('running', 'pending'):
            return
        if entry['status'] == 'running':
            process = self.processes.get(entry['owner'])
            stop_owned(entry, process)
            if process:
                process.wait(timeout=3)
        entry.pop('transport_retry_at', None)
        entry.update(status='superseded', reason=reason, ended_epoch=time.time())
        self.state['director_session'] = None
        self.event('director.superseded', {'owner': entry['owner'], 'reason': reason,
            'old_revision': entry['feedback_revision'], 'current_revision': self.state['revision']})
        self.state['last_director_revision'] = -1
        self.save()

    def enter_closeout(self):
        if self.state['phase'] == 'closeout':
            return
        self.state['phase'] = 'closeout'
        self.state['revision'] += 1
        self.interrupt_director('closeout_reserve')
        for tid, entry in self.state['tasks'].items():
            if entry['status'] == 'running':
                stop_owned(entry, self.processes.get(entry['owner']))
                self.collect_return(tid, entry, 'research_window_closed')
            elif entry['status'] == 'pending':
                entry.pop('transport_retry_at', None)
                if entry.get('resume_pending') and entry.get('return'):
                    prior = entry['return']
                    entry.pop('resume_pending', None)
                    entry.update(status=prior['status'] if prior.get('status') in TERMINAL else 'budget_exhausted',
                                 closeout_stopped=True)
                else:
                    result = failure(tid, 'Research window closed before launch', 'budget_exhausted')
                    entry.update(status=result['status'], **{'return': result})
                    write_json(self.root / 'tasks' / tid / 'RETURN.json', result)
                self.state['revision'] += 1
        non_evaluating = [e['workspace'] for e in self.state['tasks'].values() if e['status'] != 'evaluating']
        if non_evaluating:
            self.close_gpu_jobs('GPU_RESEARCH_CLOSEOUT.json', workspaces=non_evaluating)
        self.event('closeout', {'budget': self.budget_context()})
        self.state['last_director_revision'] = -1
        self.save()

    def independent_closeout(self):
        self.state['phase']='closeout'
        self.state['revision']+=1
        handoff_workspaces=[]
        for tid,entry in self.state['tasks'].items():
            if entry['status']=='evaluating':
                operation=entry['evaluation']
                stop_owned(operation,self.processes.get(operation['owner']))
                self.collect_evaluation(tid,entry)
            if entry['status']=='running':
                stop_owned(entry,self.processes.get(entry.get('owner')))
            prior_return=entry.get('return') or {}
            eligible=(tid not in self.budget.denied_owners and not entry.get('stop_requested') and
                (entry['status'] in ('running','pending') or entry.get('resume_pending') or
                 (entry['status']=='budget_exhausted' and prior_return.get('reason') in ('allocation_deadline','research_window_closed')) or
                 bool(prior_return.get('host_evaluation_error'))))
            if not eligible:
                if entry['status']=='running':
                    self.collect_return(tid,entry,'research_window_closed')
                continue
            handoff_workspaces.append(entry['workspace'])
            actual=native_session(entry['evidence']) if entry.get('evidence') else None
            if actual:
                entry.update(session=actual,resume=True)
            output=Path(entry.get('output',Path(entry['workspace'])/'RETURN.json'))
            if output.exists() and entry.get('evidence'):
                shutil.copyfile(output,Path(entry['evidence'])/'RETURN.research-end.json')
                output.unlink()
            entry.pop('transport_retry_at', None)
            entry.pop('transport_retry_delay', None)
            entry.update(status='pending',delivery_only=True,resume_pending=True,
                phase='closeout',
                research_deadline_epoch=entry.get('deadline_epoch'),
                deadline_epoch=self.config['budget']['deadline_epoch'])
        if handoff_workspaces:
            self.close_gpu_jobs('GPU_RESEARCH_CLOSEOUT.json',workspaces=handoff_workspaces)
        self.event('closeout',{'scope':'independent final handoff','original_deadline':self.config['budget']['deadline_epoch']})
        self.save()

    def run(self):
        self.recover()
        if self.state['status'] != 'running':
            if not (self.root / 'RESULT.json').exists():
                self.finish(self.state['status'], self.state.get('reason'))
            if self.config.get('final_evaluation') and 'final_evaluation' not in read_json(self.root/'RESULT.json'):
                self.evaluate_final_once()
            return
        if self.config['backend'] == 'native':
            key = os.environ.get('KAGGLE_AUTO_API_KEY')
            all_models = [self.config.get('model'), self.config.get('director_model'),
                          *(self.config.get('executor_tiers') or {}).values()]
            all_models = [m for m in all_models if isinstance(m, dict)]
            needs_gateway = any(
                (m.get('auth_mode') or self.config.get('native', {}).get('codex_auth_mode') or 'gateway') != 'chatgpt'
                or bool(m.get('fallback_model'))
                for m in all_models
            ) or bool(self.config.get('solution_api'))
            if not key:
                if needs_gateway:
                    raise ValueError('Set KAGGLE_AUTO_API_KEY for the task-owned gateway')
                key = 'codex-subscription-only'
            self.gateway_port = self.budget.start(key)
        try:
            if self.config['condition'] in ('S', 'I') and not self.state['tasks']:
                for task in self.config['independent_tasks']:
                    self.dispatch(task)
            while self.state['status'] == 'running':
                if self.stop_requested or (self.root / 'STOP').exists() or time.time() >= self.config['budget']['deadline_epoch']:
                    expired = time.time() >= self.config['budget']['deadline_epoch']
                    stop_flag = self.stop_requested or (self.root / 'STOP').exists()
                    if not stop_flag and expired and self.promote_saved_selection():
                        self.event('selection.promoted_from_saved', {'reason': 'original_deadline', 'task_id': self.state['selection']['task_id']})
                        break
                    stop_reason = 'Interrupted' if self.stop_requested else 'User stop requested'
                    if stop_flag and self.promote_saved_selection(allow_stopped=True, finish_status='stopped', finish_reason=stop_reason):
                        self.event('selection.promoted_from_saved', {'reason': stop_reason, 'task_id': self.state['selection']['task_id'], 'status': 'stopped'})
                        break
                    self.finish('budget_exhausted' if expired else 'failed',
                                'Original deadline reached' if expired else stop_reason)
                    break
                for tid, entry in self.state['tasks'].items():
                    if entry['status'] == 'evaluating':
                        operation = entry['evaluation']
                        process = self.processes.get(operation['owner'])
                        if process and process.poll() is not None:
                            self.collect_evaluation(tid, entry)
                        elif time.time() >= operation.get('deadline_epoch', entry['deadline_epoch']):
                            stop_owned(operation, process)
                            self.collect_evaluation(tid, entry)
                        continue
                    if entry['status'] != 'running':
                        continue
                    process = self.processes.get(entry['owner'])
                    done = process and process.poll() is not None
                    now_ep = time.time()
                    expired = now_ep >= entry['deadline_epoch']
                    exhausted = entry['owner'] in self.budget.denied_owners
                    wrap_up_due = (
                        not done
                        and not expired
                        and not exhausted
                        and not entry.get('delivery_only')
                        and not entry.get('stop_requested')
                        and self.state['phase'] == 'research'
                        and entry.get('research_cutoff_epoch') is not None
                        and now_ep >= float(entry['research_cutoff_epoch'])
                        and now_ep < float(entry['deadline_epoch']) - 5.0
                    )
                    if wrap_up_due:
                        self._enter_task_wrap_up(tid, entry, process)
                        continue
                    if done or expired or (exhausted and self.budget.denied_reasons.get(entry['owner']) != 'closeout_reserved'):
                        if expired or exhausted:
                            stop_owned(entry, process)
                        elif process:
                            stop_owned(entry, process)  # Reap any remaining descendants of a failed helper.
                        self.collect_return(tid, entry, None if done else 'allocation_deadline' if expired else 'model_allocation_exhausted')
                if (self.config['condition'] in ('S','I') and self.state['phase']=='research' and
                        time.time()>=self.research_deadline()):
                    if not any(e['status'] == 'evaluating' for e in self.state['tasks'].values()):
                        if self.choose_best():break
                        if time.time()<self.config['budget']['deadline_epoch']:
                            self.independent_closeout()
                if self.config['condition'] == 'D':
                    director_now = self.state.get('director')
                    director_active = bool(director_now and director_now.get('status') in ('running', 'pending'))
                    if self.state['phase'] == 'research' and self.state.get('deferred_director_wake') and not director_active:
                        coalesce_s = float(self.config.get(
                            'director_checkpoint_coalesce_seconds',
                            1500 if self.config['backend'] == 'native' else 0,
                        ) or 0)
                        occupied_now = sum(e['status'] in ('pending', 'running', 'evaluating') for e in self.state['tasks'].values())
                        last_dir_done = self.state.get('last_director_completed_epoch') or self.config['started_epoch']
                        if occupied_now < self.config['max_executors'] or (time.time() - last_dir_done) >= coalesce_s:
                            self.state['deferred_director_wake'] = False
                            self.state['revision'] += 1
                            self.save()
                    if self.state['phase'] == 'research':
                        self._check_early_stop()
                    if (self.budget.closeout_active() or (self.config.get('research_stop_policy') == 'fixed-deadline' and time.time() >= self.research_deadline())) and self.state['phase'] != 'closeout':
                        self.enter_closeout()
                    director = self.state.get('director')
                    if director and director.get('status') in ('running', 'pending'):
                        waiting_retry = director['status'] == 'pending'
                        process = self.processes.get(director['owner'])
                        done = not waiting_retry and process and process.poll() is not None
                        if not done and (director['feedback_revision'] != self.state['revision'] or director['phase'] != self.state['phase']):
                            self.interrupt_director('new_return_or_phase')
                        elif director['owner'] in self.budget.denied_owners or (waiting_retry and
                                (self.budget.exhausted() or time.time() >= director['deadline_epoch'])):
                            if (self.state['phase'] == 'closeout' or time.time() >= self.research_deadline()) and self.promote_saved_selection():
                                self.event('selection.promoted_from_saved', {'reason': 'closeout_budget_exhausted', 'task_id': self.state['selection']['task_id']})
                                break
                            self.finish('budget_exhausted', 'Whole-system model budget exhausted during Director turn')
                            break
                        elif waiting_retry:
                            if time.time() >= director['transport_retry_at']:
                                self.resume_director(director, 'provider_transport')
                        elif not done and (loop_hit := self._director_compaction_loop_check(director)) is not None:
                            rev_key = str(self.state['revision'])
                            retries_map = self.state.setdefault('director_compaction_retries', {})
                            retries = int(retries_map.get(rev_key, 0))
                            max_retries = int(self.config.get('director_compaction_max_retries', 1))
                            self.event('director.compaction_loop_aborted', {
                                **(loop_hit or {}),
                                'owner': director['owner'],
                                'resume': bool(director.get('resume')),
                                'retry': retries,
                                'max_retries': max_retries,
                            })
                            if retries < max_retries and not self.budget.exhausted() and time.time() < director['deadline_epoch']:
                                retries_map[rev_key] = retries + 1
                                self.interrupt_director('compaction_loop')
                                continue
                            stop_owned(director, process)
                            if process:
                                process.wait(timeout=3)
                            self.state['director_session'] = None
                            if self.state['phase'] == 'closeout' and self.promote_saved_selection():
                                self.event('selection.promoted_from_saved', {'reason': 'compaction_loop_exhausted', 'task_id': self.state['selection']['task_id']})
                                break
                            fail_reason = f"Director compaction loop persisted after fresh-session retry ({(loop_hit or {}).get('new_compacts')} compactions)"
                            if self.promote_saved_selection(allow_stopped=True, finish_status='failed', finish_reason=fail_reason):
                                self.event('selection.promoted_from_saved', {'reason': 'compaction_loop_exhausted', 'task_id': self.state['selection']['task_id'], 'status': 'failed'})
                                break
                            self.finish('failed', fail_reason)
                            break
                        elif not done and self.director_review_due(director):
                            self.review_idle_director(director)
                            continue
                        elif done:
                            director['status'] = 'completed'
                            try:
                                exit_path = Path(director['evidence']) / 'EXIT.json'
                                if not exit_path.is_file():
                                    raise RuntimeError('Director helper ended before Host exit receipt; inspect ' +
                                                       str(Path(director['evidence']) / 'helper.log'))
                                self._record_subscription_usage(director['owner'], director['evidence'])
                                if read_json(exit_path).get('exit_code') != 0:
                                    self.state['director_session'] = None
                                    if director.get('resume'):
                                        actual_fail_sess = _live_codex_session_id(director['evidence'], director.get('session'))
                                        fail_tele = self._collect_director_session_telemetry(director, actual_fail_sess)
                                        if (fail_tele['compacted_in_turn'] or _is_codex_compaction_error(director['evidence'])) and not self.budget.exhausted() and time.time() < director['deadline_epoch']:
                                            rev_key = str(self.state['revision'])
                                            retries_map = self.state.setdefault('director_compaction_retries', {})
                                            retries = int(retries_map.get(rev_key, 0))
                                            max_retries = int(self.config.get('director_compaction_max_retries', 1))
                                            if retries < max_retries:
                                                retries_map[rev_key] = retries + 1
                                                self.event('director.compaction_failure_retry', {
                                                    'owner': director['owner'],
                                                    'session': actual_fail_sess,
                                                    'new_compacts': fail_tele['new_compacts'],
                                                    'remote_compact_error': _is_codex_compaction_error(director['evidence']),
                                                    'retry': retries,
                                                })
                                                director['status'] = 'failed'
                                                self.state['last_director_revision'] = -1
                                                self.save()
                                                continue
                                    interruption=(native_recovery_reason(director['evidence'])
                                                  if self.plugins.has('transport_recovery') else None)
                                    if interruption == 'subscription_quota':
                                        has_fallback = self._handle_subscription_quota('director', director)
                                        if has_fallback and not self.budget.exhausted() and time.time() < director['deadline_epoch']:
                                            if director.get('resume'):
                                                # Cannot replay a delta_update prompt onto a brand-new gateway session;
                                                # re-enter start_director() for a full-context turn on fallback_model.
                                                director['status'] = 'failed'
                                                self.state['last_director_revision'] = -1
                                                self.save()
                                                continue
                                            director.update(session=str(uuid.uuid4()), resume=False)
                                            self.resume_director(director, 'subscription_quota')
                                            continue
                                    if interruption == 'provider_transport' and self.queue_director_transport(director):
                                        continue
                                    session = (native_retry_session(director, interruption)
                                               if interruption != 'provider_transport' and not self.budget.exhausted() else None)
                                    if session:
                                        director.update(session=session,resume=True)
                                        self.resume_director(director, interruption)
                                        continue
                                    raise RuntimeError('Director native execution failed; any raw output is retained')
                                decision = read_json(director['output'])
                                archive_out = director.get('archive_output')
                                if archive_out and str(Path(archive_out).resolve()) != str(Path(director['output']).resolve()):
                                    Path(archive_out).parent.mkdir(parents=True, exist_ok=True)
                                    shutil.copyfile(director['output'], archive_out)
                                self.state['last_director_completed_epoch'] = time.time()
                                meta = director.get('_snapshot_meta') or {}
                                actual_sess = _live_codex_session_id(director['evidence'], director.get('session'))
                                if self._director_session_reuse_enabled() and actual_sess:
                                    prev_turns = int((self.state.get('director_session') or {}).get('turns', 0)) if director.get('resume') else 0
                                    tele = self._collect_director_session_telemetry(director, actual_sess)
                                    self.state['director_session'] = {
                                        'session': actual_sess,
                                        'turns': prev_turns + 1,
                                        'last_revision': director['feedback_revision'],
                                        'seen_candidate_ids': meta.get('seen_candidate_ids', []),
                                        'seen_research_ids': meta.get('seen_research_ids', []),
                                        'task_sigs': meta.get('task_sigs', {}),
                                        'research_count': meta.get('research_count', 0),
                                        'model': meta.get('model'),
                                        'auth_mode': meta.get('auth_mode'),
                                        'workspace': meta.get('workspace'),
                                        'last_input_tokens': tele['last_input_tokens'],
                                        'max_input_tokens': tele['max_input_tokens'],
                                        'model_context_window': tele['model_context_window'],
                                        'compaction_count': tele['compaction_count'],
                                        'compacted_in_turn': tele['compacted_in_turn'],
                                    }
                                    self.event('director.session_metrics', {
                                        'owner': director['owner'],
                                        'session': actual_sess,
                                        'resume': bool(director.get('resume')),
                                        'turns': prev_turns + 1,
                                        'last_input_tokens': tele['last_input_tokens'],
                                        'max_input_tokens': tele['max_input_tokens'],
                                        'model_context_window': tele['model_context_window'],
                                        'compaction_count': tele['compaction_count'],
                                        'compacted_in_turn': tele['compacted_in_turn'],
                                    })
                                # A limit may have been reached during this model response.
                                if (self.budget.closeout_active() or (self.config.get('research_stop_policy') == 'fixed-deadline' and time.time() >= self.research_deadline())) and self.state['phase'] != 'closeout':
                                    self.enter_closeout()
                                self.apply_decision(decision)
                            except ValueError as error:
                                self.reject_decision(str(error))
                            except (OSError, RuntimeError, KeyError, TypeError) as error:
                                self.state['director_session'] = None
                                if self.state['phase'] == 'closeout' and self.promote_saved_selection():
                                    self.event('selection.promoted_from_saved', {'reason': str(error), 'task_id': self.state['selection']['task_id']})
                                elif self.promote_saved_selection(allow_stopped=True, finish_status='failed', finish_reason=str(error)):
                                    self.event('selection.promoted_from_saved', {'reason': str(error), 'task_id': self.state['selection']['task_id'], 'status': 'failed'})
                                else:
                                    self.finish('failed', str(error))
                    if self.state['status'] == 'running':
                        self.sync_help_requests(wake_director=True)
                    active = (
                        any(e['status'] in ('running', 'pending', 'evaluating') for e in self.state['tasks'].values())
                        or any(isinstance(j, dict) and j.get('status') == 'running'
                               for j in (self.state.get('async_research_jobs') or {}).values())
                    )
                    director = self.state.get('director')
                    if self.state['status'] == 'running' and (not director or director.get('status') not in ('running', 'pending')):
                        waiting_for_closeout = (
                            self.state['phase'] == 'research' and
                            self.config.get('research_stop_policy') == 'fixed-deadline' and
                            time.time() < self.research_deadline() and
                            any(d.get('based_on_revision') == self.state['revision'] and
                                (d.get('action') == 'wait' or d.get('action') in ('finish','checkpoint') and d.get('idle_rationale'))
                                for d in self.state['decisions'].values()))
                        self._observe_idle_wait(active=active, waiting_for_closeout=waiting_for_closeout, director=director)
                        if self.state['phase'] == 'closeout' and any(e['status'] == 'evaluating' for e in self.state['tasks'].values()):
                            pass
                        elif self.state['revision'] != self.state['last_director_revision']:
                            self.start_director()
                        elif not active and not waiting_for_closeout:
                            if self.state['phase'] == 'closeout' and self.promote_saved_selection():
                                self.event('selection.promoted_from_saved', {'reason': 'closeout_idle', 'task_id': self.state['selection']['task_id']})
                            else:
                                self.finish('failed', 'Director left no active work or final candidate')
                elif self.state['tasks'] and all(e['status'] in TERMINAL for e in self.state['tasks'].values()):
                    if not self.choose_best():
                        self.finish('failed', 'No completed candidate under preregistered selection rule')
                if self.state['status'] == 'running' and (self.state['phase']=='research' or self.config['condition'] in ('S','I')):
                    self.start_pending()
                if self.state['status'] == 'running':
                    if self.config['condition'] != 'D':
                        self.sync_help_requests(wake_director=False)
                    self.poll_async_research()
                    self.plugins.dispatch_hook('on_tick', self)
                self.publish_live()
                time.sleep(.05)
        except Exception as error:
            self.event('controller.failed', {'error_type': type(error).__name__, 'reason': str(error),
                'traceback': traceback.format_exc()})
            self.finish('failed', type(error).__name__ + ': ' + str(error))
        finally:
            self.plugins.dispatch_hook('on_shutdown', self)
            for tid, entry in self.state['tasks'].items():
                if entry['status'] == 'evaluating':
                    operation = entry['evaluation']
                    stop_owned(operation, self.processes.get(operation['owner']))
                    self.collect_evaluation(tid, entry)
                if entry['status'] == 'pending' and 'transport_retry_at' in entry:
                    expired = self.state['status'] == 'budget_exhausted'
                    self.finish_return(tid, entry, failure(tid, self.state.get('reason') or 'Controller closed the run',
                                                         'budget_exhausted' if expired else 'stopped'))
            director = self.state.get('director')
            if director and director.get('status') == 'pending':
                director.pop('transport_retry_at', None)
                director.update(status='stopped', reason=self.state.get('reason') or 'Controller closed the run',
                                ended_epoch=time.time())
            for jid, proc in list(self.async_research_processes.items()):
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                self.async_research_processes.pop(jid, None)
            for entry in [*self.state['tasks'].values(), self.state.get('director')]:
                if entry and entry.get('status') == 'running':
                    stop_owned(entry, self.processes.get(entry.get('owner')))
                    if entry.get('owner') in self.state['tasks']:
                        self.collect_return(entry['owner'], entry, 'original_deadline' if self.state['status'] == 'budget_exhausted' else 'Controller closed the run')
                    else:
                        entry.update(status='stopped', reason=self.state.get('reason') or 'Controller closed the run', ended_epoch=time.time())
            for process in self.processes.values():
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
            try:
                self.evaluate_final_once()
            finally:
                self.close_gpu_jobs('GPU_SHUTDOWN.json')
                self.budget.close()
                self.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--stop', action='store_true')
    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    if args.status:
        print(json.dumps(read_json(root / 'STATE.json'), ensure_ascii=False))
        return 0
    if args.stop:
        if not (root / 'CONFIG.json').exists():
            raise ValueError('No task-owned run exists here')
        write_json(root / 'STOP', {'requested_epoch': time.time()})
        state = read_json(root / 'STATE.json')
        for entry in [*state['tasks'].values(), state.get('director')]:
            if entry and entry.get('status') == 'running':
                stop_owned(entry)
            elif entry and entry.get('status') == 'evaluating' and entry.get('evaluation'):
                stop_owned(entry['evaluation'])
        return 0
    config = read_json(args.config) if args.config else None
    with locked(root):
        controller = Controller(root, config, args.resume)
        def stop(*_):
            controller.stop_requested = True
        previous = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            controller.run()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return 0 if controller.state['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
