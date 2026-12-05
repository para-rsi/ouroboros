"""Validate the run configuration and freeze the inputs and implementation."""

import copy
import math
from pathlib import Path
import shutil
import subprocess
import time

from rsi_agent.bridge import METHOD_VERSIONS, execution_policy, read_json, write_json
from rsi_agent.director_artifacts import _file_sha256_prefix, freeze_candidate, snapshot
from rsi_agent.director_budget import ModelBudget, optional_limit
from rsi_agent.director_native import _host_python, host_cli_command
from rsi_agent.harnesses.base import load_harness
from rsi_agent.plugins.plugin_api import PluginManager

HERE = Path(__file__).resolve().parent
ROLE_VERSION = 'director-executor-v17'

IMPLEMENTATION_FILES = (
    'director.py',
    'director_artifacts.py',
    'director_budget.py',
    'director_context.py',
    'director_evaluation.py',
    'director_help.py',
    'help_protocol.py',
    'director_inputs.py',
    'director_native.py',
    'director_outcomes.py',
    'director_ranking.py',
    'director_research.py',
    'director_turns.py',
    'director_views.py',
    'director_workers.py',
    'mcp_binding.py',
    'model_zoo.py',
    'comp_repo.py',
)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate(config):
    if config.get('schema_version') != 1 or config.get('condition') not in ('S', 'I', 'D'):
        raise ValueError('Use schema_version 1 and condition S, I or D')
    if config.get('backend') not in ('native', 'simulation'):
        raise ValueError('Choose native or explicitly marked simulation backend')
    if type(config.get('max_executors')) is not int or config['max_executors'] < 1:
        raise ValueError('Declare a positive executor capacity for this task resource binding')
    plugins = PluginManager.from_config(config)
    budget = config['budget']
    if config['backend']=='native':
        if type(config.get('director_idle_turn_seconds',180)) is not int or config.get('director_idle_turn_seconds',180)<=0:
            raise ValueError('Director idle control-turn seconds must be a positive integer')
        policy=config.setdefault('research_stop_policy','fixed-deadline')
        if policy!='fixed-deadline':
            raise ValueError('Native S/I/D research comparisons require fixed-deadline')
        usd=budget.get('api_usd_limit')
        if usd is not None:
            if type(usd) not in (int,float) or not math.isfinite(usd) or usd<0:
                raise ValueError('Shared API dollar limit must be finite and nonnegative')
            priced_model = (config['model'].get('fallback_model')
                            if config['model'].get('auth_mode') == 'chatgpt' else config['model'])
            if priced_model and priced_model.get('name'):
                price=ModelBudget.checked_price(config.get('api_pricing',{}),priced_model['name'])
                if price['max_output_tokens']<budget['max_output_tokens']:
                    raise ValueError('Priced model output bound is below the requested research output limit')
        config.setdefault('delivery_reserve_seconds',config.get('closeout',{}).get('seconds',0))
        if config['condition']=='D' and config.get('closeout',{}).get('seconds',0)!=config['delivery_reserve_seconds']:
            raise ValueError('Use one matching delivery/Director closeout reserve inside the original window')
    plugins.dispatch_hook('validate_config', config)
    execution_policy(config.get('research_stop_policy', 'agent-decides'),config.get('delivery_reserve_seconds',0))
    for key in ('deadline_epoch', 'max_output_tokens'):
        if not positive(budget.get(key)):
            raise ValueError('Explicit positive whole-system budget required: ' + key)
    for key in ('model_requests', 'request_bytes'):
        if budget.get(key) is not None and not positive(budget[key]):
            raise ValueError('Optional budget limit must be positive: ' + key)
    if any(type(budget[k]) is not int for k in ('model_requests', 'request_bytes', 'max_output_tokens') if budget.get(k) is not None):
        raise ValueError('Request, byte and output limits must be integers')
    gpu_seconds = budget.get('gpu_seconds')
    binding = config.get('mcp', {}).get('binding', {})
    if gpu_seconds == 0 and binding.get('gpu_mib',0) and binding.get('gpu_seconds_budget') != 0:
        raise ValueError('CPU-only budget must not retain a GPU service time allocation')
    if gpu_seconds != 0:
        if (type(gpu_seconds) is not int or gpu_seconds <= 0 or
                binding.get('gpu_seconds_budget') != gpu_seconds or not binding.get('gpu_mib')):
            raise ValueError('GPU use requires a matching whole-group Host GPU time/memory binding')
    if config.get('u_enabled', False):
        raise ValueError('U is disabled in architecture comparisons')
    evaluation = config.get('evaluation')
    if evaluation and (not evaluation.get('metric') or evaluation.get('mode') not in ('min', 'max') or
                       not isinstance(evaluation.get('command'), list)):
        raise ValueError('Host evaluation requires an explicit metric, direction and scorer argv')
    delivery = config.get('delivery_validation')
    if delivery and (not evaluation or delivery.get('metric') != 'delivery_valid' or
                     delivery.get('mode') != 'max' or not isinstance(delivery.get('command'), list)):
        raise ValueError('Delivery qualification needs development evaluation and a delivery_valid scorer')
    reserve = config.get('closeout', {})
    if (config['backend']=='native' and config['condition']=='D' and
            budget.get('api_usd_limit') is not None and reserve.get('model_requests',0)):
        dollars=reserve.get('api_usd')
        if type(dollars) not in (int,float) or not math.isfinite(dollars) or not 0<=dollars<=budget['api_usd_limit']:
            raise ValueError('Declare Director closeout API dollars inside the shared limit')
    for key in ('seconds', 'model_requests'):
        value = reserve.get(key, 0)
        if type(value) is not int or value < 0:
            raise ValueError('Closeout reserves must be nonnegative integers')
    if reserve and config['condition'] != 'D':
        raise ValueError('Director closeout reserve applies to D; S/I keep their own completion contract')
    if reserve.get('model_requests',0) and budget.get('model_requests') is None:
        raise ValueError('Request closeout reserve needs a declared request limit; time-only runs reserve seconds')
    if reserve.get('api_usd',0) and budget.get('api_usd_limit') is None:
        raise ValueError('Dollar closeout reserve needs a declared dollar limit; time-only runs reserve seconds')
    if reserve.get('model_requests', 0) >= optional_limit(budget,'model_requests') or reserve.get('seconds', 0) >= budget['deadline_epoch'] - time.time():
        raise ValueError('Closeout reserve must fit inside this round total')
    if config['backend'] == 'native':
        if not config.get('authorization_ref'):
            raise ValueError('Native execution needs this task\'s budget authorization reference')
        executor = config['native'].get('executor', 'claude')
        load_harness(executor).validate_native_config(config['native'], config)
        preflight = read_json(config['preflight_path'])
        checks = {item['name']: item for item in preflight.get('checks', [])}
        if preflight.get('status') not in ('ready', 'untested') or preflight.get('blockers'):
            raise ValueError('Common preflight is blocked; preserve blockers and untested conditions')
        if checks.get('namespace', {}).get('status') != 'pass':
            raise ValueError('A CPU namespace probe must pass; model routing remains untested until the authorized run')
        if preflight.get('versions', {}).get('host_source') != str(Path(config['native']['host_source']).resolve()):
            raise ValueError('Preflight must check this exact Host source')
        for key in ('deadline_epoch', 'model_requests', 'request_bytes', 'max_output_tokens', 'gpu_seconds'):
            if checks.get('budget.' + key, {}).get('evidence') != budget.get(key):
                raise ValueError('Preflight budget differs: ' + key)
    if config['condition'] in ('S', 'I'):
        tasks = config['independent_tasks']
        if len(tasks) != (1 if config['condition'] == 'S' else config['max_executors']):
            raise ValueError('S needs one task; I needs its declared independent instances')
        if config['condition'] == 'I' and config['selection'].get('mode') not in ('min', 'max'):
            raise ValueError('I selection needs a preregistered metric and min/max direction')
    return config


def resolve_startpoint_lineage(config, inputs_dir=None):
    """Extract optional dual-startpoint lineage (`historical_anchor` vs `runnable_code_parent`)."""
    lineage = {}
    candidate_files = []
    if inputs_dir is not None:
        base = Path(inputs_dir)
        candidate_files.extend([
            base / 'startpoint' / 'STARTPOINT_MANIFEST.json',
            base / 'STARTPOINT_MANIFEST.json',
            base.parent / 'STARTPOINT_MANIFEST.json',
            base / 'STARTPOINT.json',
        ])
    elif isinstance(config, dict):
        sp = (config.get('task') or {}).get('startpoint')
        if sp:
            sp_p = Path(sp)
            candidate_files.extend([
                sp_p / 'STARTPOINT_MANIFEST.json',
                sp_p.parent / 'STARTPOINT_MANIFEST.json',
            ])
        if config.get('startpoint_manifest'):
            candidate_files.append(Path(config['startpoint_manifest']))
    for fp in candidate_files:
        try:
            if fp.is_file():
                doc = read_json(fp)
                if isinstance(doc, dict):
                    src = doc.get('startpoint_lineage') if isinstance(doc.get('startpoint_lineage'), dict) else doc
                    for k in ('historical_anchor', 'runnable_code_parent', 'replay_gap', 'eligibility_note'):
                        if k in src and src[k] is not None and k not in lineage:
                            lineage[k] = copy.deepcopy(src[k])
        except (OSError, ValueError, TypeError):
            pass
    if isinstance(config, dict):
        for cfg_src in (config.get('startpoint_lineage'), (config.get('task') or {}).get('startpoint_lineage')):
            if isinstance(cfg_src, dict):
                for k in ('historical_anchor', 'runnable_code_parent', 'replay_gap', 'eligibility_note'):
                    if k in cfg_src and cfg_src[k] is not None:
                        lineage[k] = copy.deepcopy(cfg_src[k])
    if not lineage:
        return None
    if lineage.get('replay_gap') is None:
        hist = lineage.get('historical_anchor') if isinstance(lineage.get('historical_anchor'), dict) else {}
        runp = lineage.get('runnable_code_parent') if isinstance(lineage.get('runnable_code_parent'), dict) else {}
        h_dev = hist.get('dev_score')
        r_dev = runp.get('dev_score')
        if type(h_dev) in (int, float) and math.isfinite(h_dev) and type(r_dev) in (int, float) and math.isfinite(r_dev):
            lineage['replay_gap'] = round(float(r_dev) - float(h_dev), 8)
    return lineage


def bind_startpoint(config):
    config = copy.deepcopy(config)
    if config.get('startpoint_manifest'):
        manifest = read_json(config['startpoint_manifest'])
        selected = manifest['selected']
        if manifest.get('status') != 'ready' or selected['evaluation'].get('valid') is not True:
            raise ValueError('The common starting point needs a valid Host preparation receipt')
        old = config['task']['startpoint']
        config['task']['startpoint'] = selected['startpoint']
        for task in config.get('independent_tasks', []):
            if task['startpoint'] == old:
                task['startpoint'] = selected['startpoint']
        config.setdefault('evaluation', manifest['evaluation'])
    return config


def git_version(path):
    path = Path(path).resolve()
    # A source export can live inside an unrelated workspace repository.
    # Only a repository tracking this package's marker owns its revision.
    if not (path / 'pyproject.toml').is_file():
        return None
    tracked = subprocess.run(['git', '-C', str(path), 'ls-files', '--error-unmatch', '--', 'pyproject.toml'],
                             capture_output=True, text=True)
    if tracked.returncode:
        return None
    result = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def ensure_competition_t0_baseline(controller):
    t0_rec = controller._competition_t0_record()
    if t0_rec is None:
        return False
    controller.state.setdefault('candidates', []).append(t0_rec)
    controller.save()
    return True


def register_baselines(controller):
    manifest=controller.root/'inputs/STARTPOINT.json'
    if controller.config.get('delivery_validation') and manifest.is_file():
        for baseline in read_json(manifest).get('candidates',[]):
            receipt=baseline['evaluation'];delivery=receipt.get('delivery',{})
            if delivery.get('valid') is not True:
                continue
            tid='baseline-'+baseline['id'];folder=controller.root/'candidates'/tid
            paths=freeze_candidate({'path':receipt['candidate'],'delivery_path':delivery['candidate']},folder)
            result={'status':'completed','task_id':tid,'candidate':paths,'delivery_validation':delivery,
                'evaluation':{'config':{'metric':receipt['metric'],'mode':receipt['mode'],
                    'protocol':receipt['protocol'],'receipt':baseline['host_evaluation']},
                    'results':{**receipt['results'],receipt['metric']:receipt['value']}},
                'host_evaluation':baseline['host_evaluation']}
            controller.state['candidates'].append({'id':tid,'task_id':tid,'return':result,
                'candidate_sha256':_file_sha256_prefix(paths.get('path')),
                'source':'host_qualified_startpoint','next_plan':None,'plan_status':'not_applicable',
                'code_parent_candidate_id':None,'family':'baseline','deanchored':False,
                'inspiration_ids':[],'followups':[]})
        controller.save()
    controller.ensure_competition_t0_baseline()


def prepare_inputs(controller):
    inputs = controller.root / 'inputs'
    inputs.mkdir()
    snap_kw = dict(
        allow_readonly_symlinks=controller._allow_readonly_symlinks(),
        forbidden_symlink_roots=controller._forbidden_symlink_roots(),
    )
    for key in ('p_path', 'm_path'):
        snapshot(controller.config['inputs'][key], inputs / key, **snap_kw)
    for i, source in enumerate(controller.config['inputs'].get('history_paths', [])):
        snapshot(source, inputs / 'history' / str(i), **snap_kw)
    snapshot(controller.config['task']['startpoint'], inputs / 'startpoint', **snap_kw)
    controller.plugins.dispatch_hook('on_prepare_inputs', controller, inputs)
    zoo_src = controller.config['inputs'].get('zoo_path')
    if zoo_src and Path(zoo_src).is_dir():
        snapshot(zoo_src, inputs / 'zoo', workspace_copy=True, **snap_kw)
    goal_src = controller.config['inputs'].get('goal_md')
    if goal_src and Path(goal_src).is_file():
        shutil.copyfile(goal_src, inputs / 'GOAL.md')
    disc_src = controller.config['inputs'].get('discussions_brief')
    if disc_src and Path(disc_src).is_file():
        shutil.copyfile(disc_src, inputs / 'DISCUSSIONS_BRIEF.md')
    diag_src = controller.config['inputs'].get('residual_diagnosis')
    if diag_src and Path(diag_src).is_file():
        shutil.copyfile(diag_src, inputs / 'RESIDUAL_DIAGNOSIS.md')
    if controller.config.get('startpoint_manifest'):
        shutil.copyfile(controller.config['startpoint_manifest'], inputs / 'STARTPOINT.json')
    manifest_doc = {'root': str(inputs), 'p_path': str(inputs / 'p_path'),
        'p_entrypoint': str(inputs / 'p_path/SKILL.md'), 'm_entrypoint': str(inputs / 'm_path/INDEX.md'),
        'm_path': str(inputs / 'm_path'), 'startpoint': str(inputs / 'startpoint'),
        'history_paths': [str(inputs / 'history' / str(i)) for i, _ in enumerate(controller.config['inputs'].get('history_paths', []))]}
    if (inputs / 'GOAL.md').is_file():
        manifest_doc['goal_md'] = str(inputs / 'GOAL.md')
    if (inputs / 'DISCUSSIONS_BRIEF.md').is_file():
        manifest_doc['discussions_brief'] = str(inputs / 'DISCUSSIONS_BRIEF.md')
    if (inputs / 'RESIDUAL_DIAGNOSIS.md').is_file():
        manifest_doc['residual_diagnosis'] = str(inputs / 'RESIDUAL_DIAGNOSIS.md')
    if (inputs / 'deanchor_startpoint').is_dir():
        manifest_doc['deanchor_startpoint'] = str(inputs / 'deanchor_startpoint')
    if (inputs / 'zoo').is_dir():
        manifest_doc['zoo_path'] = str(inputs / 'zoo')
        if (inputs / 'zoo/INDEX.md').is_file():
            manifest_doc['zoo_entrypoint'] = str(inputs / 'zoo/INDEX.md')
    sp_lineage = resolve_startpoint_lineage(controller.config, inputs)
    if sp_lineage:
        manifest_doc['startpoint_lineage'] = sp_lineage
    write_json(inputs / 'manifest.json', manifest_doc)
    prepared_path = inputs/'STARTPOINT.json'
    if prepared_path.exists():
        prepared = read_json(prepared_path)
        selected = prepared['selected']
        manifest = read_json(inputs/'manifest.json')
        manifest['prepared_startpoint'] = {'manifest':str(prepared_path),
            'candidate_file':Path(selected['candidate']).name,
            'metric':selected['evaluation']['metric'],'value':selected['evaluation']['value'],
            'valid':selected['evaluation']['valid'],'source_coverage':prepared.get('source_coverage',{}),
            'frontiers':prepared.get('frontiers',{})}
        write_json(inputs/'manifest.json',manifest)
    role_prefix = 'competition_' if controller._is_competition() else ''
    for role in ('director', 'executor'):
        shutil.copyfile(HERE / f'{role_prefix}{role}_role.md', inputs / f'{role}_role.md')
    implementation = controller.root / 'implementation'
    implementation.mkdir()
    for name in implementation_files(controller.config):
        shutil.copyfile(HERE / name, implementation / name)
    plugin_files = {}
    for src in controller.plugins.source_files():
        plugin_files[str(src)] = __import__('hashlib').sha256(src.read_bytes()).hexdigest()
    write_json(implementation / 'PLUGIN_SNAPSHOT.json', {
        'schema_version': 1, 'plugins': controller.plugins.names(), 'files': plugin_files,
    })
    scope = (
        'all' if controller.config['backend'] == 'native' and controller.config.get('evaluation')
        else ('native' if controller.config['backend'] == 'native'
              else ('evaluation' if controller.config.get('evaluation') else None))
    )
    if scope:
        subprocess.run(
            host_cli_command(
                controller.config['native']['host_source'],
                'implementation-snapshot',
                '--output', str(implementation),
                '--scope', scope,
                host_python=_host_python(controller.config),
            ),
            check=True,
            capture_output=True,
            text=True,
        )
    preflight = controller.config.get('preflight_path')
    if preflight:
        shutil.copyfile(preflight, inputs / 'PREFLIGHT.json')
    write_json(controller.root / 'VERSIONS.json', {
        'code_commit': git_version(HERE.parent.parent), 'methods': {**METHOD_VERSIONS, 'P': controller.config['inputs']['p_version']},
        'p_source': controller.config['inputs']['p_path'], 'm_source': controller.config['inputs']['m_path'],
        'p_version': controller.config['inputs']['p_version'], 'm_version': controller.config['inputs']['m_version'],
        'role_version': ROLE_VERSION, 'roles': ['inputs/director_role.md', 'inputs/executor_role.md'],
        'method_delivery': 'exact frozen P/M entry text inline; readonly reference paths',
        'closeout': controller.config.get('closeout', {}), 'director_feedback_protocol': 'revisioned supersession/v3',
        'research_stop_policy': controller.config.get('research_stop_policy', 'agent-decides'),
        'delivery_reserve_seconds': controller.config.get('delivery_reserve_seconds', 0),
        'history_sources': controller.config['inputs'].get('history_paths', []),
        'host_commit': git_version(controller.config.get('native', {}).get('host_source', HERE)),
        'u_enabled': False, 'backend': controller.config['backend']})
    controller._ensure_orientation_skeleton()


def implementation_files(config):
    return IMPLEMENTATION_FILES + (('task_api.py',) if config.get('solution_api') else ())


def check_implementation(controller):
    for name in implementation_files(controller.config):
        if (controller.root / 'implementation' / name).read_bytes() != (HERE / name).read_bytes():
            raise ValueError('Implementation changed since startup; preserve this run and use a new batch')
    plugin_snap = controller.root / 'implementation' / 'PLUGIN_SNAPSHOT.json'
    if plugin_snap.is_file():
        recorded = read_json(plugin_snap)
        if recorded.get('plugins') != controller.plugins.names():
            raise ValueError('Active plugins changed since startup; preserve this run and use a new batch')
        for src_str, digest in (recorded.get('files') or {}).items():
            src_path = Path(src_str)
            if not src_path.is_file() or __import__('hashlib').sha256(src_path.read_bytes()).hexdigest() != digest:
                raise ValueError('Plugin implementation changed since startup; preserve this run and use a new batch')
    if controller.config['backend'] == 'native' or controller.config.get('evaluation'):
        implementation = controller.root / 'implementation'
        if not (implementation / 'HOST_IMPLEMENTATION.json').is_file():
            raise ValueError('Host implementation snapshot missing since startup')
        verify = subprocess.run(
            host_cli_command(
                controller.config['native']['host_source'],
                'implementation-snapshot',
                '--verify', str(implementation),
                host_python=_host_python(controller.config),
            ),
            capture_output=True,
            text=True,
        )
        if verify.returncode:
            raise ValueError('Host implementation changed since startup')


def validate_native_bindings(controller):
    config = controller.config
    root = controller.root
    for reference in config['native'].get('readonly_paths', []):
        source = reference['source'] if isinstance(reference, dict) else reference
        if root.is_relative_to(Path(source).resolve()):
            raise ValueError('Readonly resource mapping would expose this run and sibling investigators')
    final=config.get('final_evaluation')
    if final:
        private=[Path(p).resolve() for p in [final['evidence'],*final.get('private_paths',[])]]
        visible=[config['task']['startpoint'],config['inputs']['p_path'],config['inputs']['m_path'],
                 *config['inputs'].get('history_paths',[]),str(root/'tasks'),str(root/'director')]
        ws_root=controller.default_gpu_workspace_root()
        if ws_root is not None:visible.append(str(ws_root))
        shared_root=controller.shared_cache_root()
        if shared_root is not None:visible.append(str(shared_root))
        visible += [r['source'] if isinstance(r,dict) else r for r in config['native'].get('readonly_paths',[])]
        registry=config.get('mcp',{}).get('resource_registry')
        if registry:
            resources=read_json(registry)
            visible += [r['path'] for r in resources.get('roots',[])]
            visible += [loc['path'] for a in resources.get('assets',[]) for loc in a.get('locations',[])]
        if any(p.is_relative_to(Path(v).resolve()) for p in private for v in visible):
            raise ValueError('Private final holdout must not be exposed through inputs, readonly paths or resource inventory')
    if config['budget'].get('gpu_seconds', 0) > 0:
        env_file = config.get('mcp', {}).get('host_environment_file')
        if env_file and Path(env_file).is_file():
            host_env = read_json(env_file)
            if isinstance(host_env, dict):
                shared_ws = str(host_env.get('RSI_GPU_SHARED_WORKSPACE', '')).lower() in ('1', 'true', 'yes', 'on')
                rbase = host_env.get('RSI_REMOTE_BASE')
                lbase = host_env.get('RSI_REMOTE_LOCAL_BASE')
                explicit_ws = config.get('native', {}).get('workspace_root')
                if shared_ws and rbase and explicit_ws:
                    if not Path(explicit_ws).resolve().is_relative_to(Path(rbase).resolve()):
                        raise ValueError(
                            f"GPU shared workspace mismatch: workspace_root ({explicit_ws}) "
                            f"must reside under RSI_REMOTE_BASE ({rbase})"
                        )
                if shared_ws and rbase and lbase and Path(rbase).resolve() != Path(lbase).resolve():
                    raise ValueError(
                        f"GPU shared workspace mismatch: RSI_REMOTE_BASE ({rbase}) != RSI_REMOTE_LOCAL_BASE ({lbase})"
                    )
                if shared_ws and rbase and config.get('profile') == 'competition':
                    rbase_p = Path(rbase).resolve()
                    run_parent = root.parent.resolve()
                    if (rbase_p.name == 'gpu-runtime'
                            and rbase_p.parent.parent == run_parent.parent
                            and rbase_p.parent != run_parent):
                        raise ValueError(
                            f"Cross-round GPU workspace leak: RSI_REMOTE_BASE ({rbase_p}) points to sibling run "
                            f"{rbase_p.parent.name!r}, expected {run_parent.name!r}"
                        )
