"""Model tier routing plugin: director_model + executor_tiers (standard/frontier)."""
from pathlib import Path
from rsi_agent.director_budget import ModelBudget
from rsi_agent.plugins.plugin_api import ControllerPlugin


def _validate_model_cfg(model_cfg, label, config):
    if not isinstance(model_cfg, dict) or not isinstance(model_cfg.get('name'), str) or not model_cfg['name']:
        raise ValueError(f'{label} must be a dict with non-empty model name')
    auth_mode = model_cfg.get('auth_mode')
    if auth_mode not in (None, 'gateway', 'chatgpt'):
        raise ValueError(f'{label}.auth_mode must be "gateway" or "chatgpt": {auth_mode}')
    fb = model_cfg.get('fallback_model')
    if fb is not None:
        if not isinstance(fb, dict) or not isinstance(fb.get('name'), str) or not fb['name']:
            raise ValueError(f'{label}.fallback_model must be a dict with non-empty model name')
        if fb.get('auth_mode') not in (None, 'gateway'):
            raise ValueError(f'{label}.fallback_model.auth_mode must be gateway')
    if auth_mode == 'chatgpt' and config.get('backend') == 'native':
        native = config.get('native', {})
        if native.get('executor', 'claude') != 'codex':
            raise ValueError(f'{label}.auth_mode="chatgpt" requires native.executor="codex"')
        auth_file = Path(native.get('codex_auth_file') or (Path.home() / '.codex/auth.json')).expanduser()
        if not auth_file.is_file():
            raise ValueError(f'Codex subscription auth file missing for {label}: {auth_file}')


class TierRoutingPlugin(ControllerPlugin):
    name = 'tier_routing'

    def validate_config(self, config):
        if config.get('model'):
            _validate_model_cfg(config['model'], 'model', config)
        if config.get('director_model'):
            _validate_model_cfg(config['director_model'], 'director_model', config)
        tiers = config.get('executor_tiers')
        run_out_cap = (config.get('budget') or {}).get('max_output_tokens')
        if tiers is not None:
            if not isinstance(tiers, dict) or not tiers or any(
                    not isinstance(k, str) or not k or not isinstance(v, dict)
                    or not isinstance(v.get('name'), str) or not v['name']
                    for k, v in tiers.items()):
                raise ValueError('executor_tiers must map non-empty tier names to model configs with a name')
            for k, v in tiers.items():
                _validate_model_cfg(v, f'executor_tiers.{k}', config)
                tier_cap = v.get('max_output_tokens')
                if tier_cap is not None:
                    if type(tier_cap) is not int or tier_cap <= 0:
                        raise ValueError(f'executor_tiers.{k}.max_output_tokens must be a positive integer')
                    if type(run_out_cap) is int and tier_cap > run_out_cap:
                        raise ValueError(f'executor_tiers.{k}.max_output_tokens exceeds budget.max_output_tokens')
        budget = config['budget']
        if config['backend'] == 'native' and budget.get('api_usd_limit') is not None:
            for model_cfg in (config.get('director_model'), *(tiers or {}).values()):
                if not model_cfg:
                    continue
                target = model_cfg.get('fallback_model') if model_cfg.get('auth_mode') == 'chatgpt' else model_cfg
                if not target:
                    continue
                price = ModelBudget.checked_price(config.get('api_pricing', {}), target['name'])
                if price['max_output_tokens'] < budget['max_output_tokens']:
                    raise ValueError('Priced model output bound is below the requested research output limit')

    def extend_schema(self, role, schema):
        if role == 'director':
            task_props = schema['properties']['tasks']['items']['properties']
            task_req = schema['properties']['tasks']['items']['required']
            task_props['executor_tier'] = {'type': ['string', 'null']}
            if 'executor_tier' not in task_req:
                task_req.append('executor_tier')
            budget_schema = task_props.get('budget')
            if isinstance(budget_schema, dict) and isinstance(budget_schema.get('properties'), dict):
                budget_schema['properties']['max_output_tokens'] = {'type': ['integer', 'null']}
                b_req = budget_schema.setdefault('required', [])
                if 'max_output_tokens' not in b_req:
                    b_req.append('max_output_tokens')

    def prompt_guidance(self, role, controller):
        if role == 'director':
            return (
                '模型分层与输出上限路由（executor_tier / budget.max_output_tokens）：当上下文声明不同模型的executor_tiers时，'
                '合并、复验、回放与常规扫参默认派给standard档，把frontier档精准留给新范式设计、架构突破与根因诊断；'
                '任务级budget.max_output_tokens不得超过全局与档位上限。'
            )
        return None

    def on_init(self, controller, resume):
        tiers = controller.config.get('executor_tiers') or {}
        for tid, entry in controller.state['tasks'].items():
            tier = entry.get('executor_tier') or (entry.get('task') or {}).get('executor_tier')
            if tier and tier in tiers:
                controller.budget.owner_models[tid] = tiers[tier]

    def resolve_raw_model_cfg(self, controller, role, entry):
        if role == 'director':
            return controller.config.get('director_model') or controller.config['model']
        tier = entry.get('executor_tier') or (entry.get('task') or {}).get('executor_tier')
        tiers = controller.config.get('executor_tiers') or {}
        if tier and tier in tiers:
            return tiers[tier]
        return controller.config['model']

    def resolve_model_cfg(self, controller, role, entry):
        raw = self.resolve_raw_model_cfg(controller, role, entry)
        if hasattr(controller, '_effective_model_cfg'):
            return controller._effective_model_cfg(raw)
        return raw

    def on_dispatch(self, controller, task, entry, allowed_sources, candidate_by_source):
        tier = task.get('executor_tier')
        tiers = controller.config.get('executor_tiers') or {}
        if tier is not None:
            if not isinstance(tier, str) or tier not in tiers:
                raise ValueError('Unknown executor_tier: ' + str(tier))
        task_out_cap = (task.get('budget') or {}).get('max_output_tokens')
        if task_out_cap is not None:
            if type(task_out_cap) is not int or task_out_cap <= 0:
                raise ValueError(f'Executor budget.max_output_tokens ({task_out_cap}) must be a positive integer')
            run_out_cap = controller.config['budget']['max_output_tokens']
            # Enforce strict run & tier ceilings whenever executor_tiers or competition profile is configured;
            # legacy non-tiered configs clamp safely at turn start for backwards compatibility.
            if tiers or controller.config.get('profile') == 'competition':
                tier_cfg = tiers.get(tier) if tier else None
                tier_cap = tier_cfg.get('max_output_tokens') if isinstance(tier_cfg, dict) else None
                allowed_cap = min(run_out_cap, tier_cap) if (type(tier_cap) is int and tier_cap > 0) else run_out_cap
                if task_out_cap > allowed_cap:
                    scope = f"tier '{tier}' ceiling" if (type(tier_cap) is int and tier_cap < run_out_cap) else 'run ceiling'
                    raise ValueError(
                        f'Executor budget.max_output_tokens ({task_out_cap}) exceeds {scope} ({allowed_cap})'
                    )
        entry['executor_tier'] = tier
        if tier:
            effective = self.resolve_model_cfg(controller, 'executor', entry)
            controller.budget.owner_models[task['id']] = effective

    def on_start_turn(self, controller, owner, role, workspace, entry, spec):
        effective = self.resolve_model_cfg(controller, role, entry)
        spec['model'] = effective['name']
        spec['auth_mode'] = effective.get('auth_mode') or controller.config.get('native', {}).get('codex_auth_mode') or 'gateway'
        effort = effective.get('reasoning_effort')
        if (role == 'director'
                and entry.get('director_invocation', 0) > 0
                and entry.get('phase', 'research') == 'research'
                and effective.get('routine_reasoning_effort')):
            effort = effective['routine_reasoning_effort']
        if effort:
            spec['reasoning_effort'] = effort
        if effective.get('model_context_window'):
            spec['model_context_window'] = int(effective['model_context_window'])
        if effective.get('model_auto_compact_token_limit'):
            spec['model_auto_compact_token_limit'] = int(effective['model_auto_compact_token_limit'])
        run_cap = int(controller.config['budget']['max_output_tokens'])
        tier_cap = effective.get('max_output_tokens')
        task_cap = (entry.get('task') or {}).get('budget', {}).get('max_output_tokens') if role == 'executor' else None
        effective_cap = run_cap
        if type(tier_cap) is int and tier_cap > 0:
            effective_cap = min(effective_cap, tier_cap)
        if type(task_cap) is int and task_cap > 0:
            effective_cap = min(effective_cap, task_cap)
        spec['max_output_tokens'] = effective_cap
        if role == 'executor' and entry.get('executor_tier'):
            spec['executor_tier'] = entry['executor_tier']
        entry['effective_invocation'] = {
            'invocation': entry.get('native_invocations'),
            'role': role,
            'model': spec['model'],
            'auth_mode': spec['auth_mode'],
            'executor_tier': entry.get('executor_tier') if role == 'executor' else None,
            'reasoning_effort': spec.get('reasoning_effort'),
            'max_output_tokens': spec['max_output_tokens'],
            'spec_path': (str(spec['evidence']) + '/SPEC.json') if spec.get('evidence') else None,
        }
        if spec['auth_mode'] == 'gateway':
            controller.budget.owner_models[owner] = effective

    def on_build_director_context(self, controller, context):
        tiers = controller.config.get('executor_tiers')
        if tiers:
            run_cap = int(controller.config['budget']['max_output_tokens'])
            context['executor_tiers'] = {k: v['name'] for k, v in tiers.items()}
            context['executor_tier_specs'] = {
                k: {
                    'model': v['name'],
                    'auth_mode': v.get('auth_mode') or controller.config.get('native', {}).get('codex_auth_mode') or 'gateway',
                    'reasoning_effort': v.get('reasoning_effort'),
                    'max_output_tokens_cap': int(v.get('max_output_tokens') or run_cap),
                }
                for k, v in tiers.items()
            }
            by_tier = {}
            for entry in (controller.state.get('tasks') or {}).values():
                if not isinstance(entry, dict):
                    continue
                t_name = entry.get('executor_tier') or (entry.get('task') or {}).get('executor_tier') or 'default'
                by_tier[t_name] = by_tier.get(t_name, 0) + 1
            total_disp = sum(by_tier.values())
            frontier_disp = by_tier.get('frontier', 0)
            frontier_share = round(frontier_disp / total_disp, 3) if total_disp else 0.0
            distinct_std = (
                'standard' in tiers and 'frontier' in tiers
                and tiers['standard'].get('name') != tiers['frontier'].get('name')
            )
            usage_info = {
                'by_tier': by_tier,
                'total_dispatches': total_disp,
                'frontier_dispatches': frontier_disp,
                'frontier_share': frontier_share,
            }
            policy = controller.config.get('executor_tier_policy') or {}
            max_share = float(policy.get('max_frontier_share', 0.80))
            if distinct_std and total_disp >= 4 and frontier_share >= max_share:
                usage_info['tier_budget_alert'] = (
                    f'frontier_share={frontier_share:.0%} ({frontier_disp}/{total_disp}) >= {max_share:.0%}; '
                    'route routine merge/replay/screening tasks to standard tier.'
                )
            context['executor_tier_usage'] = usage_info
