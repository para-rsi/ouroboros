"""Archive lineage plugin: family tags, parent links, children_count, and pool projection."""
from pathlib import Path

from rsi_agent.plugins.plugin_api import ControllerPlugin


class ArchiveLineagePlugin(ControllerPlugin):
    name = 'archive_lineage'

    def extend_schema(self, role, schema):
        if role == 'director':
            task_props = schema['properties']['tasks']['items']['properties']
            task_req = schema['properties']['tasks']['items']['required']
            task_props['family'] = {'type': ['string', 'null']}
            if 'family' not in task_req:
                task_req.append('family')
        else:
            schema['properties']['family'] = {'type': ['string', 'null']}
            if 'family' not in schema['required']:
                schema['required'].append('family')

    def prompt_guidance(self, role, controller):
        if role == 'director':
            return (
                '统一验真档案与家族谱系：candidate_pool对每个经Host验证的候选提供parent_id、family、'
                'children_count与workspace（可作下一棒startpoint）；派发任务时可按需指定family（算法/表示家族短标签）。'
                '入档与终选解耦：新家族V1原型只要通过Host正确性验真且具备优化空间即可入档，不拉低最终交付；'
                '高收益主线可保持连续checkpoint原地深挖，无需每步拆为冷启动短任务；对档案中children_count==0'
                '且已有清晰改进路径或跨折局部优势的V1，及时派发精修或定向融合，明显高成本且缺乏可行改进路径的V1仅留档不锁死算力。'
            )
        if role == 'executor':
            return (
                '家族标签、连续深挖与踏脚石入档约定：入档与最终交付解耦——新构建的算法家族V1原型只要通过官方正确性验证'
                '且具备清晰优化空间（即使首版暂落后于重度打磨的基线），仍应如实登记candidate并填写family标签交给Host验真入档'
                '（保留可复现源码在工作区），随后用action=finish交回Director统筹后续精修或换线，绝不会拉低最终交付（终选只交付合格最优解）。'
                '反之，当本线已取得实质正增益且工作区留有可复用缓存/模型与明确下一棒递进假设时，应继续使用action=checkpoint'
                '原地连续深挖并配对照消融，直至边际收益枯竭再action=finish；仅禁止用action=checkpoint提交无代码/无实验改动的同分重复旧成品。'
            )
        return None

    def children_counts(self, state):
        counts = {}
        for t_id, t_entry in state.get('tasks', {}).items():
            parents = set()
            for key in ('inherited_candidate_id', 'plan_followup_candidate_id'):
                pid = t_entry.get(key)
                if pid and not pid.startswith(t_id + ':'):
                    parents.add(pid)
            for pid in parents:
                counts[pid] = counts.get(pid, 0) + 1
        return counts

    def on_dispatch(self, controller, task, entry, allowed_sources, candidate_by_source):
        tid = task['id']
        family = (task.get('family') if isinstance(task.get('family'), str) and task.get('family')
                  else (task.get('line_id') or tid))
        entry['family'] = family

    def on_record_candidate(self, controller, tid, entry, result, candidate_record):
        family = (result.get('family') if isinstance(result.get('family'), str) and result.get('family')
                  else (entry.get('family') or entry['task'].get('line_id') or tid))
        candidate_record['family'] = family

    def on_build_director_context(self, controller, context):
        counts = self.children_counts(controller.state)
        by_id = {r.get('id'): r for r in controller.state.get('candidates', []) if r.get('id')}
        terminal = {'completed', 'refuted', 'failed', 'blocked', 'budget_exhausted', 'stopped'}
        sel = controller.config.get('selection') or {}
        ev_cfg = controller.config.get('evaluation') or {}
        metric = sel.get('metric') or ev_cfg.get('metric')
        mode = sel.get('mode') or ev_cfg.get('mode') or 'max'
        higher_is_better = mode != 'min'

        def _better(a, b):
            return (a > b) if higher_is_better else (a < b)

        overall_best = None
        best_by_family = {}
        best_by_slice = {}
        skip_slice_keys = {
            metric, 'valid', 'rows', 'molecules', 'samples', 'delivery_valid',
            'distinct_test_curves', 'query_rows', 'competition_rows',
            'unique_prompts', 'pred_unique_classes', 'n_folds', 'elapsed_seconds',
        }

        for item in context.get('candidate_pool', []):
            cid = item.get('id')
            rec = by_id.get(cid)
            if rec is None:
                continue
            t_entry = controller.state['tasks'].get(rec['task_id'])
            ws = (t_entry['workspace'] if t_entry and t_entry.get('status') in terminal
                  and Path(t_entry['workspace']).exists() else None)
            fam = rec.get('family')
            item.update({
                'parent_id': rec.get('code_parent_candidate_id'),
                'family': fam,
                'children_count': counts.get(cid, 0),
                'workspace': ws,
            })
            res = ((rec.get('return') or {}).get('evaluation') or {}).get('results')
            if not isinstance(res, dict) or res.get('valid') is False:
                continue
            val = res.get(metric) if metric else None
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if overall_best is None or _better(val, overall_best[0]):
                    overall_best = (val, cid)
                if fam:
                    cur = best_by_family.get(fam)
                    if cur is None or _better(val, cur[0]):
                        best_by_family[fam] = (val, cid)
            slices_map = {}
            for k, v in res.items():
                if k in skip_slice_keys or isinstance(v, bool):
                    continue
                if isinstance(v, (int, float)):
                    slices_map[k] = v
                elif isinstance(v, dict) and k in ('slices', 'fold_slices', 'source_slices'):
                    for sk, sv in v.items():
                        if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                            slices_map[f'{k}.{sk}'] = sv
            for sk, sv in slices_map.items():
                cur = best_by_slice.get(sk)
                if cur is None or _better(sv, cur[0]):
                    best_by_slice[sk] = (sv, cid)

        roles_by_id = {}
        if overall_best is not None:
            roles_by_id.setdefault(overall_best[1], []).append('overall_best')
        for fam, (_, cid) in best_by_family.items():
            roles_by_id.setdefault(cid, []).append(f'family_best:{fam}')
        for sk, (_, cid) in best_by_slice.items():
            roles_by_id.setdefault(cid, []).append(f'slice_best:{sk}')

        for item in context.get('candidate_pool', []):
            roles = roles_by_id.get(item.get('id'))
            if roles:
                item['archive_roles'] = roles

        if overall_best is not None or best_by_family:
            context['archive_frontier'] = {
                'metric': metric,
                'mode': mode,
                'overall_best': {'id': overall_best[1], 'value': overall_best[0]} if overall_best else None,
                'by_family': {fam: {'id': cid, 'value': val} for fam, (val, cid) in best_by_family.items()},
                'by_slice': {sk: {'id': cid, 'value': val} for sk, (val, cid) in list(best_by_slice.items())[:12]},
            }
