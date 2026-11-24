"""De-anchoring and cross-family inspiration mounting plugin."""
from pathlib import Path

from rsi_agent.plugins.plugin_api import ControllerPlugin


class DeanchorInspirationsPlugin(ControllerPlugin):
    name = 'deanchor_inspirations'

    def extend_schema(self, role, schema):
        if role == 'director':
            task_props = schema['properties']['tasks']['items']['properties']
            task_req = schema['properties']['tasks']['items']['required']
            task_props['deanchor'] = {'type': 'boolean'}
            task_props['inspiration_ids'] = {'type': 'array', 'items': {'type': 'string'}}
            for field in ('deanchor', 'inspiration_ids'):
                if field not in task_req:
                    task_req.append(field)

    def prompt_guidance(self, role, controller):
        if role == 'director':
            return (
                '去锚定与跨家族杂交原语：candidate_pool记录每个候选的deanchored与inspiration_ids。'
                '派发任务时可按需指定：1) deanchor=true（物理隐藏标为anchor的旧源码只读挂载、inputs/history及非引用终态工作区，'
                '用于局部饱和或需打破旧代码锚定时的白纸绿地起草）；2) inspiration_ids（只读挂载1–2个已入档候选及其终态工作区，'
                '供跨家族杂交或将单目标/单切片跨折稳健高手尽早定向融合）。'
            )
        if role == 'executor':
            return (
                '去锚定与跨家族借鉴：当上下文deanchor=true时，你处于白纸绿地模式，请基于题目数学/物理规格与官方验证器'
                '从零构造新算法家族，不依赖旧补丁源码。若上下文提供inspirations，这些经Host验证的跨家族候选目录与终态工作区'
                '已只读挂载，可按需借鉴组件或做定向融合。'
            )
        return None

    def on_prepare_inputs(self, controller, inputs_dir):
        from rsi_agent.director import snapshot
        if controller.config['inputs'].get('deanchor_startpoint'):
            snapshot(controller.config['inputs']['deanchor_startpoint'], inputs_dir / 'deanchor_startpoint')

    def inspiration_records(self, controller, inspiration_ids):
        terminal = {'completed', 'failed', 'blocked', 'budget_exhausted', 'stopped'}
        records = []
        by_id = {r.get('id'): r for r in controller.state.get('candidates', []) if r.get('id')}
        for cid in inspiration_ids or []:
            rec = by_id.get(cid)
            if not rec:
                continue
            compact = controller.compact_return(rec.get('return')) or {}
            cand = compact.get('candidate') or {}
            t_entry = controller.state['tasks'].get(rec['task_id'])
            ws = (t_entry['workspace'] if t_entry and t_entry.get('status') in terminal
                  and Path(t_entry['workspace']).exists() else None)
            c_dir = str(Path(cand['path']).parent) if isinstance(cand, dict) and cand.get('path') else None
            records.append({
                'id': cid,
                'task_id': rec['task_id'],
                'family': rec.get('family'),
                'parent_id': rec.get('code_parent_candidate_id'),
                'workspace': ws,
                'candidate_dir': c_dir,
                'candidate_path': cand.get('path') if isinstance(cand, dict) else None,
                'evaluation': compact.get('evaluation'),
                'conclusion': compact.get('conclusion'),
            })
        return records

    def on_dispatch(self, controller, task, entry, allowed_sources, candidate_by_source):
        deanchor = bool(task.get('deanchor', False))
        raw_inspirations = task.get('inspiration_ids') or []
        if not isinstance(raw_inspirations, list) or any(not isinstance(cid, str) or not cid for cid in raw_inspirations):
            raise ValueError('inspiration_ids must be a list of candidate ids')
        insp_ids = list(dict.fromkeys(raw_inspirations))
        if insp_ids:
            if controller.config['condition'] == 'I':
                raise ValueError('Condition I forbids cross-instance inspiration_ids')
            known_ids = {r.get('id') for r in controller.state.get('candidates', []) if r.get('id')}
            missing = [cid for cid in insp_ids if cid not in known_ids]
            if missing:
                raise ValueError('Unknown inspiration candidate_id: ' + ', '.join(missing))
        common = (controller.root / 'inputs/startpoint').resolve()
        deanchor_sp = (controller.root / 'inputs/deanchor_startpoint').resolve()
        if deanchor and Path(entry['source']).resolve() == common and deanchor_sp.is_dir():
            entry['source'] = str(deanchor_sp)
            entry['workspace_copy'] = False
        entry['deanchor'] = deanchor
        entry['inspiration_ids'] = insp_ids

    def on_start_turn(self, controller, owner, role, workspace, entry, spec):
        terminal = {'completed', 'failed', 'blocked', 'budget_exhausted', 'stopped'}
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
            allowed_inputs = [
                str(p) for p in (
                    inputs_dir / 'p_path', inputs_dir / 'm_path', inputs_dir / 'startpoint',
                    inputs_dir / 'deanchor_startpoint', inputs_dir / 'manifest.json',
                    inputs_dir / 'STARTPOINT.json', inputs_dir / 'executor_role.md',
                ) if p.exists()
            ]
            spec['readonly'] = allowed_inputs + spec['readonly']
            # Remove terminal sibling workspaces not explicitly selected as inspirations.
            terminal_ws = {e['workspace'] for e in controller.state['tasks'].values() if e['status'] in terminal}
            spec['readonly'] = [p for p in spec['readonly'] if p not in terminal_ws]
        if role == 'executor':
            insp_ids = set(entry.get('inspiration_ids') or [])
            if insp_ids and controller.config['condition'] == 'D':
                for record in controller.state['candidates']:
                    if record.get('id') not in insp_ids:
                        continue
                    cand = (record.get('return') or {}).get('candidate')
                    if isinstance(cand, dict) and cand.get('path'):
                        parent = Path(cand['path']).parent
                        if parent.exists() and not parent.is_relative_to(Path(workspace)):
                            spec['readonly'].append(str(parent))
                    src_entry = controller.state['tasks'].get(record['task_id'])
                    if src_entry and src_entry.get('status') in terminal and Path(src_entry['workspace']).exists():
                        src_ws = Path(src_entry['workspace'])
                        if not src_ws.is_relative_to(Path(workspace)):
                            spec['readonly'].append(str(src_ws))
            spec['readonly'] = list(dict.fromkeys(spec['readonly']))

    def on_build_executor_context(self, controller, tid, entry, work, context):
        if entry.get('deanchor'):
            context['inputs'] = {**context['inputs'], 'history_paths': []}
        context['deanchor'] = bool(entry.get('deanchor', False))
        context['inspirations'] = self.inspiration_records(controller, entry.get('inspiration_ids'))

    def on_record_candidate(self, controller, tid, entry, result, candidate_record):
        candidate_record['deanchored'] = bool(entry.get('deanchor', False))
        candidate_record['inspiration_ids'] = list(entry.get('inspiration_ids') or [])

    def on_build_director_context(self, controller, context):
        by_id = {r.get('id'): r for r in controller.state.get('candidates', []) if r.get('id')}
        for item in context.get('candidate_pool', []):
            rec = by_id.get(item.get('id'))
            if rec is None:
                continue
            item['deanchored'] = bool(rec.get('deanchored', False))
            item['inspiration_ids'] = list(rec.get('inspiration_ids') or [])
        anchor_targets = [
            item.get('target') or item.get('source')
            for item in controller.config.get('native', {}).get('readonly_paths', [])
            if isinstance(item, dict) and item.get('anchor')
        ]
        if anchor_targets:
            context['deanchor_anchor_targets'] = anchor_targets
