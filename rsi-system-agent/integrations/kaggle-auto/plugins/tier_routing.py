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
        if tiers is not None:
            if not isinstance(tiers, dict) or not tiers or any(
                    not isinstance(k, str) or not k or not isinstance(v, dict)
                    or not isinstance(v.get('name'), str) or not v['name']
                    for k, v in tiers.items()):
                raise ValueError('executor_tiers must map non-empty tier names to model configs with a name')
            for k, v in tiers.items():
                _validate_model_cfg(v, f'executor_tiers.{k}', config)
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

    def prompt_guidance(self, role, controller):
        if role == 'director':
            return (
                '模型分层路由（executor_tier）：当上下文声明executor_tiers时，派发任务可按需指定executor_tier——'
                '规格清晰、接口与断言写死的训练复现/参数扫描/固定协议对照/机械合并可派standard（1轮受阻即升级）；'
                '开放探索、绿地构造、强耦合重构与复杂跨家族融合派frontier。'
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
        if spec['auth_mode'] == 'gateway':
            controller.budget.owner_models[owner] = effective

    def on_build_director_context(self, controller, context):
        if controller.config.get('executor_tiers'):
            context['executor_tiers'] = {k: v['name'] for k, v in controller.config['executor_tiers'].items()}
