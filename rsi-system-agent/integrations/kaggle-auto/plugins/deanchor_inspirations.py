"""De-anchoring, cross-family inspiration mounting, and explicit upstream dependency handoff."""
import os
from pathlib import Path

from rsi_agent.plugins.plugin_api import ControllerPlugin

_TERMINAL = frozenset({'completed', 'refuted', 'failed', 'blocked', 'budget_exhausted', 'stopped'})
_INHERITABLE_EXTS = frozenset({
    '.py', '.pkl', '.npz', '.npy', '.pt', '.pth', '.ckpt',
    '.csv', '.parquet', '.json', '.joblib', '.onnx',
})
_SKIP_DIRS = frozenset({
    '.agent-home', 'control', 'artifacts', '__pycache__', '.git', '.agents', 'logs', 'mid-staging',
})
_SKIP_FILES = frozenset({
    'TASK.json', 'RETURN.json', 'SAVE.json', 'CANDIDATE_CHECKPOINT.json',
    'GPU_REQUEST.json', 'GPU_RESPONSE.json', 'GPU_CONTROL_REQUEST.json',
    'GPU_CONTROL_RESPONSE.json', 'MID_FEEDBACK.json', 'checks.json',
})


def _norm_rel_artifact(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError('required_artifacts file entry must be a non-empty relative path string')
    clean = raw.strip().replace('\\', '/')
    while clean.startswith('./'):
        clean = clean[2:]
    if not clean or clean.startswith('/'):
        raise ValueError(f'required_artifacts path must be relative: {raw!r}')
    parts = [p for p in clean.split('/') if p]
    if not parts or any(p in ('..', '.') for p in parts):
        raise ValueError(f'required_artifacts path must not contain traversal segments: {raw!r}')
    return '/'.join(parts)


def _list_inheritable_files(root: Path | None, limit: int = 16) -> list[str]:
    """Bounded shallow scan of reusable upstream code/artifact files (depth <= 3)."""
    if root is None or not root.is_dir():
        return []
    found: list[str] = []
    root_depth = len(root.parts)
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            cur = Path(dirpath)
            depth = len(cur.parts) - root_depth
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith('.'))
            if depth >= 3:
                dirnames[:] = []
            for fname in sorted(filenames):
                if fname in _SKIP_FILES or fname.startswith('.'):
                    continue
                if Path(fname).suffix.lower() not in _INHERITABLE_EXTS:
                    continue
                rel = str((cur / fname).relative_to(root))
                found.append(rel)
                if len(found) >= limit:
                    return found
    except OSError:
        pass
    return found


def _candidate_roots(controller, rec: dict) -> list[tuple[str, Path]]:
    """Return ordered (artifact_source, root_path) pairs: archived version FIRST, terminal workspace SECOND."""
    roots: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    cand = (rec.get('return') or {}).get('candidate')
    if isinstance(cand, dict) and cand.get('path'):
        c_dir = Path(cand['path']).parent
        if c_dir.is_dir():
            c_res = c_dir.resolve()
            roots.append(('frozen_candidate', c_res))
            seen.add(c_res)
    t_entry = (controller.state.get('tasks') or {}).get(rec.get('task_id'))
    if t_entry and t_entry.get('workspace'):
        ws = Path(t_entry['workspace'])
        if ws.is_dir():
            ws_res = ws.resolve()
            if ws_res not in seen:
                roots.append(('terminal_workspace', ws_res))
                seen.add(ws_res)
    if rec.get('source') == 'host_qualified_startpoint':
        sp = controller.root / 'inputs/startpoint'
        if sp.is_dir():
            sp_res = sp.resolve()
            if sp_res not in seen:
                roots.append(('startpoint', sp_res))
                seen.add(sp_res)
    return roots


def _all_records(controller) -> list[dict]:
    if hasattr(controller, '_all_candidate_records'):
        return controller._all_candidate_records()
    return list(controller.state.get('candidates', []))


class DeanchorInspirationsPlugin(ControllerPlugin):
    name = 'deanchor_inspirations'

    def extend_schema(self, role, schema):
        if role == 'director':
            task_props = schema['properties']['tasks']['items']['properties']
            task_req = schema['properties']['tasks']['items']['required']
            task_props['deanchor'] = {'type': 'boolean'}
            task_props['inspiration_ids'] = {'type': 'array', 'items': {'type': 'string'}}
            task_props['required_artifacts'] = {
                'type': ['array', 'null'],
                'items': {
                    'type': 'object',
                    'additionalProperties': False,
                    'required': ['candidate_id', 'files'],
                    'properties': {
                        'candidate_id': {'type': 'string'},
                        'files': {'type': 'array', 'items': {'type': 'string'}},
                    },
                },
            }
            for field in ('deanchor', 'inspiration_ids', 'required_artifacts'):
                if field not in task_req:
                    task_req.append(field)

    def prompt_guidance(self, role, controller):
        if role == 'director':
            return (
                '去锚定、跨家族借鉴与显式上游依赖：candidate_pool记录每个候选的deanchored、inspiration_ids与可继承文件。'
                '派发任务时可按需指定：1) deanchor=true（物理隐藏标为anchor的旧源码、inputs/history及非引用终态工作区）；'
                '2) inspiration_ids（只读挂载1–2个已入档候选及其终态工作区）；'
                '3) required_artifacts（[{candidate_id, files}]，由Host在派发前核验必需文件并自动只读挂载，缺项将即时返回原因）。'
            )
        if role == 'executor':
            return (
                '去锚定与上游依赖交接：当上下文deanchor=true时，你处于白纸绿地模式，请基于题目规格与官方验证器从零构造新家族。'
                '若上下文提供inspirations或resolved_dependencies，这些经Host派发前核验的上游候选目录、工作区及必需文件已只读挂载，可直接读取复用。'
            )
        return None

    def on_prepare_inputs(self, controller, inputs_dir):
        from rsi_agent.director import snapshot
        if controller.config['inputs'].get('deanchor_startpoint'):
            snapshot(
                controller.config['inputs']['deanchor_startpoint'],
                inputs_dir / 'deanchor_startpoint',
                allow_readonly_symlinks=bool(controller._allow_readonly_symlinks()) if hasattr(controller, '_allow_readonly_symlinks') else False,
                forbidden_symlink_roots=list(controller._forbidden_symlink_roots()) if hasattr(controller, '_forbidden_symlink_roots') else [],
            )
        elif (
            (hasattr(controller, '_is_competition') and controller._is_competition())
            or controller.config['inputs'].get('cold_start_deanchor')
        ) and not (inputs_dir / 'deanchor_startpoint').exists():
            cold_dir = inputs_dir / 'deanchor_startpoint'
            cold_dir.mkdir(parents=True, exist_ok=True)
            (cold_dir / 'COLD_START.md').write_text(
                '# Cold-Start Paradigm-Break Workspace\n\n'
                'Anchor `inputs/startpoint` is intentionally hidden (`deanchor=true`).\n'
                'Build an independent algorithm, construction family, or solver from scratch using official task tools, '
                'DISCUSSIONS_BRIEF, and RESIDUAL_DIAGNOSIS.\n',
                encoding='utf-8',
            )

    def inspiration_records(self, controller, inspiration_ids):
        records = []
        by_id = {r.get('id'): r for r in _all_records(controller) if r.get('id')}
        for cid in inspiration_ids or []:
            rec = by_id.get(cid)
            if not rec:
                continue
            compact = controller.compact_return(rec.get('return')) or {}
            cand = compact.get('candidate') or {}
            t_entry = controller.state['tasks'].get(rec['task_id'])
            ws = (t_entry['workspace'] if t_entry and t_entry.get('status') in _TERMINAL
                  and Path(t_entry['workspace']).exists() else None)
            c_dir = str(Path(cand['path']).parent) if isinstance(cand, dict) and cand.get('path') else None
            ws_path = Path(ws) if ws else (Path(c_dir) if c_dir else None)
            item = {
                'id': cid,
                'task_id': rec['task_id'],
                'family': rec.get('family'),
                'parent_id': rec.get('code_parent_candidate_id'),
                'workspace': ws,
                'candidate_dir': c_dir,
                'candidate_path': cand.get('path') if isinstance(cand, dict) else None,
                'delivery_path': cand.get('delivery_path') if isinstance(cand, dict) else None,
                'inheritable_files': _list_inheritable_files(ws_path, limit=12),
                'evaluation': compact.get('evaluation'),
                'conclusion': compact.get('conclusion'),
            }
            records.append(item)
        return records

    def on_dispatch(self, controller, task, entry, allowed_sources, candidate_by_source):
        deanchor = bool(task.get('deanchor', False))
        raw_inspirations = task.get('inspiration_ids') or []
        if not isinstance(raw_inspirations, list) or any(not isinstance(cid, str) or not cid for cid in raw_inspirations):
            raise ValueError('inspiration_ids must be a list of candidate ids')
        insp_ids = list(dict.fromkeys(raw_inspirations))

        by_id = {r.get('id'): r for r in _all_records(controller) if r.get('id')}
        raw_req = task.get('required_artifacts')
        normalized_req: list[dict] = []
        resolved_deps: list[dict] = []

        if raw_req is not None:
            if not isinstance(raw_req, list):
                raise ValueError('required_artifacts must be a list of {candidate_id, files} objects or null')
            if raw_req and controller.config['condition'] == 'I':
                raise ValueError('Condition I forbids cross-instance required_artifacts')
            missing_reasons: list[str] = []
            allow_ro_sym = bool(controller._allow_readonly_symlinks()) if hasattr(controller, '_allow_readonly_symlinks') else False
            forbidden_roots = [Path(p).resolve() for p in (controller._forbidden_symlink_roots() if hasattr(controller, '_forbidden_symlink_roots') else [])]

            for item in raw_req:
                if not isinstance(item, dict):
                    raise ValueError('Each required_artifacts item must be an object with candidate_id and files')
                cid = item.get('candidate_id')
                files = item.get('files')
                if not isinstance(cid, str) or not cid.strip():
                    raise ValueError('required_artifacts.candidate_id must be a non-empty string')
                if not isinstance(files, list) or not files:
                    raise ValueError(f'required_artifacts for {cid!r} requires a non-empty files list')
                norm_files = list(dict.fromkeys(_norm_rel_artifact(f) for f in files))

                rec = by_id.get(cid)
                if rec is None:
                    missing_reasons.append(f"candidate '{cid}' not found in registered candidates")
                    continue
                t_entry = (controller.state.get('tasks') or {}).get(rec['task_id'])
                if t_entry is not None and t_entry.get('status') not in _TERMINAL:
                    missing_reasons.append(
                        f"candidate '{cid}' (task '{rec['task_id']}') is still '{t_entry.get('status')}' — wait for completion before depending on its files"
                    )
                    continue

                roots = _candidate_roots(controller, rec)
                if not roots:
                    missing_reasons.append(f"candidate '{cid}' has no readable workspace or candidate directory on Host")
                    continue

                for rel in norm_files:
                    hit = None
                    hit_root = None
                    hit_source = None
                    for root_kind, root in roots:
                        cand_p = root / rel
                        if not cand_p.exists():
                            continue
                        resolved = cand_p.resolve(strict=False)
                        if any(resolved.is_relative_to(fb) for fb in forbidden_roots):
                            missing_reasons.append(f"candidate '{cid}' file '{rel}' targets forbidden root")
                            hit = None
                            break
                        if not resolved.is_relative_to(root) and not allow_ro_sym:
                            continue
                        hit = cand_p
                        hit_root = root
                        hit_source = root_kind
                        break
                    if hit is None or hit_root is None:
                        sample = _list_inheritable_files(roots[-1][1], limit=8)
                        hint = f" (sample available: {', '.join(sample)})" if sample else ''
                        missing_reasons.append(
                            f"candidate '{cid}' missing '{rel}' under {[f'{k}:{r}' for k, r in roots]}{hint}"
                        )
                    else:
                        resolved_deps.append({
                            'candidate_id': cid,
                            'task_id': rec['task_id'],
                            'file': rel,
                            'artifact_source': hit_source,
                            'resolved_path': str(hit),
                            'mount_root': str(hit_root),
                            'size_bytes': hit.stat().st_size if hit.is_file() else None,
                        })
                normalized_req.append({'candidate_id': cid, 'files': norm_files})
                if cid not in insp_ids:
                    insp_ids.append(cid)

            if missing_reasons:
                raise ValueError('Pre-dispatch required_artifacts check failed: ' + '; '.join(missing_reasons))

        if insp_ids:
            if controller.config['condition'] == 'I':
                raise ValueError('Condition I forbids cross-instance inspiration_ids')
            missing = [cid for cid in insp_ids if cid not in by_id]
            if missing:
                raise ValueError('Unknown inspiration candidate_id: ' + ', '.join(missing))

        common = (controller.root / 'inputs/startpoint').resolve()
        deanchor_sp = (controller.root / 'inputs/deanchor_startpoint').resolve()
        if deanchor and Path(entry['source']).resolve() == common and deanchor_sp.is_dir():
            entry['source'] = str(deanchor_sp)
            entry['workspace_copy'] = False
        entry['deanchor'] = deanchor
        entry['inspiration_ids'] = insp_ids
        if normalized_req:
            entry['required_artifacts'] = normalized_req
            entry['resolved_dependencies'] = resolved_deps

    def on_start_turn(self, controller, owner, role, workspace, entry, spec):
        deanchor = role == 'executor' and bool(entry.get('deanchor'))
        task_native = spec['native']
        if 'readonly_paths' in task_native:
            filtered_ro = []
            for item in task_native.get('readonly_paths', []):
                if deanchor and isinstance(item, dict) and item.get('anchor'):
                    continue
                filtered_ro.append({k: v for k, v in item.items() if k != 'anchor'} if isinstance(item, dict) else item)
            task_native['readonly_paths'] = filtered_ro
        if deanchor:
            inputs_dir = controller.root / 'inputs'
            inputs_root = str(inputs_dir)
            spec['readonly'] = [p for p in spec['readonly'] if p != inputs_root]
            hide_startpoint = (inputs_dir / 'deanchor_startpoint').is_dir()
            allowed_candidates = [
                inputs_dir / 'p_path', inputs_dir / 'm_path',
                inputs_dir / 'deanchor_startpoint', inputs_dir / 'manifest.json',
                inputs_dir / 'STARTPOINT.json', inputs_dir / 'executor_role.md',
                inputs_dir / 'GOAL.md', inputs_dir / 'DISCUSSIONS_BRIEF.md',
                inputs_dir / 'RESIDUAL_DIAGNOSIS.md',
            ]
            if not hide_startpoint:
                allowed_candidates.insert(2, inputs_dir / 'startpoint')
            allowed_inputs = [str(p) for p in allowed_candidates if p.exists()]
            spec['readonly'] = allowed_inputs + spec['readonly']
            if hide_startpoint:
                sp_raw = str(inputs_dir / 'startpoint')
                sp_res = str((inputs_dir / 'startpoint').resolve())
                spec['readonly'] = [p for p in spec['readonly'] if p not in (sp_raw, sp_res)]
            # Remove terminal sibling workspaces not explicitly selected as inspirations/dependencies.
            terminal_ws = {e['workspace'] for e in controller.state['tasks'].values() if e['status'] in _TERMINAL}
            spec['readonly'] = [p for p in spec['readonly'] if p not in terminal_ws]
        if role == 'executor':
            ws_resolved = Path(workspace).resolve()
            insp_ids = set(entry.get('inspiration_ids') or [])
            if insp_ids and controller.config['condition'] == 'D':
                for record in _all_records(controller):
                    if record.get('id') not in insp_ids:
                        continue
                    cand = (record.get('return') or {}).get('candidate')
                    if isinstance(cand, dict) and cand.get('path'):
                        parent = Path(cand['path']).parent
                        if parent.exists() and not parent.resolve().is_relative_to(ws_resolved):
                            spec['readonly'].append(str(parent))
                    src_entry = controller.state['tasks'].get(record['task_id'])
                    if src_entry and src_entry.get('status') in _TERMINAL and Path(src_entry['workspace']).exists():
                        src_ws = Path(src_entry['workspace'])
                        if not src_ws.resolve().is_relative_to(ws_resolved):
                            spec['readonly'].append(str(src_ws))
            for dep in (entry.get('resolved_dependencies') or []):
                mroot = dep.get('mount_root')
                if mroot and Path(mroot).exists() and not Path(mroot).resolve().is_relative_to(ws_resolved):
                    spec['readonly'].append(str(mroot))
            spec['readonly'] = list(dict.fromkeys(spec['readonly']))

    def on_build_executor_context(self, controller, tid, entry, work, context):
        if entry.get('deanchor'):
            context['inputs'] = {**context['inputs'], 'history_paths': []}
        context['deanchor'] = bool(entry.get('deanchor', False))
        context['inspirations'] = self.inspiration_records(controller, entry.get('inspiration_ids'))
        if entry.get('resolved_dependencies'):
            context['resolved_dependencies'] = list(entry['resolved_dependencies'])

    def on_record_candidate(self, controller, tid, entry, result, candidate_record):
        candidate_record['deanchored'] = bool(entry.get('deanchor', False))
        candidate_record['inspiration_ids'] = list(entry.get('inspiration_ids') or [])
        if entry.get('required_artifacts'):
            candidate_record['required_artifacts'] = list(entry['required_artifacts'])

    def on_build_director_context(self, controller, context):
        by_id = {r.get('id'): r for r in _all_records(controller) if r.get('id')}
        tasks = controller.state.get('tasks') or {}
        for item in context.get('candidate_pool', []):
            rec = by_id.get(item.get('id'))
            if rec is None:
                continue
            item['deanchored'] = bool(rec.get('deanchored', False))
            item['inspiration_ids'] = list(rec.get('inspiration_ids') or [])
            t_entry = tasks.get(rec.get('task_id'))
            ws = (t_entry['workspace'] if t_entry and t_entry.get('status') in _TERMINAL
                  and Path(t_entry['workspace']).is_dir() else None)
            if ws:
                item['workspace'] = ws
                files = _list_inheritable_files(Path(ws), limit=10)
                if files:
                    item['inheritable_files'] = files
        anchor_targets = [
            item.get('target') or item.get('source')
            for item in controller.config.get('native', {}).get('readonly_paths', [])
            if isinstance(item, dict) and item.get('anchor')
        ]
        if anchor_targets:
            context['deanchor_anchor_targets'] = anchor_targets
