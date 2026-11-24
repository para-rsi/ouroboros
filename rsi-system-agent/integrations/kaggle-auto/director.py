"""Task-local S/I/D control using native CLI sessions and Host namespaces.

Research choices live in role instructions. This module owns dispatch identity,
isolated workspaces, one deadline/ledger, returns, and explicit final selection.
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
import sys
import tempfile
import time
import traceback
import uuid

from rsi_agent.bridge import METHOD_VERSIONS, execution_policy, process_identity, read_json, transport_interrupted, write_json
from rsi_agent.director_budget import ModelBudget, optional_limit
from rsi_agent.director_native import host_cli_command, terminate_host_tree
from rsi_agent.director_outcomes import outcome_tags
from rsi_agent.mcp_binding import prepare as prepare_mcp

HERE = Path(__file__).resolve().parent
ROLE_VERSION = 'director-executor-v17'
TERMINAL = {'completed', 'failed', 'blocked', 'budget_exhausted', 'stopped'}
LARGE_WORKSPACE_FILE_BYTES = 64 * 1024 * 1024
TASK_FIELDS = {'id', 'question', 'hypothesis', 'startpoint', 'metrics', 'rules',
               'budget', 'return_conditions', 'boundaries'}
RETURN_FIELDS = {'schema_version', 'task_id', 'status', 'conclusion', 'reason',
                 'evidence_level', 'evaluation', 'negative_findings', 'artifacts', 'raw_records', 'candidate'}


def _host_python(config):
    return (config.get('native', {}).get('host_python')
            or config.get('mcp', {}).get('resource_service_python')
            or config.get('native', {}).get('python')
            or sys.executable)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate(config):
    if config.get('schema_version') != 1 or config.get('condition') not in ('S', 'I', 'D'):
        raise ValueError('Use schema_version 1 and condition S, I or D')
    if config.get('backend') not in ('native', 'simulation'):
        raise ValueError('Choose native or explicitly marked simulation backend')
    if type(config.get('max_executors')) is not int or config['max_executors'] < 1:
        raise ValueError('Declare a positive executor capacity for this task resource binding')
    tiers = config.get('executor_tiers')
    if tiers is not None:
        if not isinstance(tiers, dict) or not tiers or any(
                not isinstance(k, str) or not k or not isinstance(v, dict) or not isinstance(v.get('name'), str) or not v['name']
                for k, v in tiers.items()):
            raise ValueError('executor_tiers must map non-empty tier names to model configs with a name')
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
            for m in (config['model'], config.get('director_model'), *(tiers or {}).values()):
                if not m:
                    continue
                price=ModelBudget.checked_price(config.get('api_pricing',{}),m['name'])
                if price['max_output_tokens']<budget['max_output_tokens']:
                    raise ValueError('Priced model output bound is below the requested research output limit')
        config.setdefault('delivery_reserve_seconds',config.get('closeout',{}).get('seconds',0))
        if config['condition']=='D' and config.get('closeout',{}).get('seconds',0)!=config['delivery_reserve_seconds']:
            raise ValueError('Use one matching delivery/Director closeout reserve inside the original window')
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
        if executor not in ('claude', 'codex'):
            raise ValueError('Native executor must be claude or codex')
        for key in ('host_source', executor, 'python'):
            if not Path(config['native'][key]).exists():
                raise ValueError('Native path does not exist: ' + key)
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


def snapshot(source, destination, workspace_copy=False, *, large_file_bytes=LARGE_WORKSPACE_FILE_BYTES):
    """Freeze small research inputs, excluding environments and Git internals."""
    source, destination = Path(source).resolve(), Path(destination)
    if destination.exists():
        return
    excluded = {'.git', '.venv', '__pycache__'}
    if workspace_copy:
        excluded |= {'control', 'artifacts', 'RETURN.json', 'TASK.json', '.mcp.json',
                     'CANDIDATE_CHECKPOINT.json', 'CANDIDATE_CHECKPOINT.receipt.json', 'SAVE.json',
                     '.agents', '.agent-home', '.engine', '.claude', '.codex',
                     'MID.json', 'MID_FEEDBACK.json'}
    readonly_linked = set()

    def copy_workspace_entry(src, dst):
        src_path = Path(src)
        if workspace_copy and src_path.is_file():
            try:
                st = src_path.stat()
                if st.st_size >= large_file_bytes:
                    if st.st_mode & 0o222:
                        src_path.chmod((st.st_mode & ~0o222) | 0o400)
                        st = src_path.stat()
                    if (st.st_mode & 0o222) == 0:
                        os.link(src, dst)
                        readonly_linked.add(Path(dst).resolve())
                        return dst
            except OSError:
                pass
        return shutil.copy2(src, dst)

    source_resolved = source.resolve()

    def ignore(folder, names):
        ignored = excluded & set(names)
        if workspace_copy and Path(folder) == source:
            ignored |= {n for n in names if n.endswith(('_REQUEST.json', '_RESPONSE.json'))}
            if 'data' in names and (Path(folder) / 'data').is_symlink():
                ignored.add('data')
        for name in set(names) - ignored:
            entry = Path(folder) / name
            if entry.is_symlink():
                link_target = os.readlink(entry)
                if workspace_copy and not os.path.isabs(link_target):
                    try:
                        resolved = (entry.parent / link_target).resolve(strict=False)
                        if resolved.is_relative_to(source_resolved):
                            continue
                    except OSError:
                        pass
                raise ValueError('Put data/model symlinks in explicit readonly_paths: ' + str(entry))
        return ignored
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='input-copy-', dir=destination.parent) as staging:
        candidate = Path(staging) / 'complete'
        shutil.copytree(source, candidate, ignore=ignore, symlinks=bool(workspace_copy),
                        copy_function=copy_workspace_entry if workspace_copy else shutil.copy2)
        # Owned copies must be writable even when the source snapshot is not,
        # except large immutable files hardlinked from an upstream workspace.
        for copied in candidate.rglob('*'):
            if copied.is_symlink():
                continue
            if copied.is_file() and copied.resolve() in readonly_linked:
                continue
            copied.chmod(copied.stat().st_mode | 0o200)
        candidate.chmod(candidate.stat().st_mode | 0o200)
        candidate.rename(destination)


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


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'LOCK').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('This run already has an active controller') from None
        yield


def stop_owned(entry, process=None):
    pid = entry.get('pid')
    known_child = process is not None and process.pid == pid
    if not pid or (not known_child and process_identity(pid) != entry.get('process_identity')):
        return
    if entry.get('backend') == 'native' and terminate_host_tree(
        entry.get('host_source'), pid, host_python=entry.get('host_python')
    ):
        if process:
            process.wait(timeout=3)
        return
    # Each native helper is the leader of a new session, never a shared shell group.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        if sig == signal.SIGTERM:
            time.sleep(.1)


def failure(task_id, reason, status='failed'):
    return {'schema_version': 1, 'task_id': task_id, 'status': status,
            'conclusion': '', 'reason': reason, 'evidence_level': 'execution_failure',
            'evaluation': {'config': None, 'results': None}, 'negative_findings': [],
            'artifacts': [], 'raw_records': [], 'candidate': None}


def native_session(evidence):
    for filename,key in [('EXIT.json','session_id'),('NATIVE_SESSION.json','actual_session')]:
        path=Path(evidence)/filename
        if path.exists():
            value=read_json(path).get(key)
            if value:return value
    return None


def _is_frozen_readonly(path, run_root=None):
    target = Path(path)
    if not target.is_file() or (target.stat().st_mode & 0o222) != 0:
        return False
    if run_root is None:
        return True
    resolved = target.resolve()
    root = Path(run_root).resolve()
    return resolved.is_relative_to(root / 'evaluations') or resolved.is_relative_to(root / 'candidates')


def freeze_file(source, target, *, run_root=None):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if os.path.samefile(source, target):
            return target
        target.unlink()
    if _is_frozen_readonly(source, run_root=run_root):
        try:
            os.link(source, target)
            return target
        except OSError:
            pass
    shutil.copyfile(source, target)
    target.chmod(0o400)
    return target


def freeze_candidate(candidate, folder, *, run_root=None):
    """Keep the scored file and its full bundle together for later inheritance."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    frozen=dict(candidate)
    for field in ('path','delivery_path'):
        if not candidate.get(field):
            continue
        source=Path(candidate[field]);name=source.name
        if field=='delivery_path' and name==Path(candidate['path']).name:
            name='delivery-'+name
        target=folder/name
        freeze_file(source, target, run_root=run_root)
        frozen[field]=str(target)
    return frozen


def native_recovery_reason(evidence):
    evidence=Path(evidence)
    exit_path=evidence/'EXIT.json'
    receipt = read_json(exit_path) if exit_path.exists() else {}
    if receipt.get('failure') == 'CODEX_STRUCTURED_OUTPUT_MISSING':
        return 'structured_output_missing'
    if receipt.get('exit_code') == 0 or receipt.get('failure') == 'CLAUDE_MAX_TURNS':
        return None
    error=receipt.get('native_error')
    if not error and (evidence/'events.jsonl').exists():
        with (evidence/'events.jsonl').open('rb') as stream:
            stream.seek(max(0,(evidence/'events.jsonl').stat().st_size-65536))
            for line in stream.read().decode(errors='replace').splitlines():
                try:event=json.loads(line)
                except ValueError:continue
                if not isinstance(event, dict):
                    continue
                kind = event.get('type')
                if kind == 'turn.failed':
                    error = event.get('error')
                elif kind == 'turn.completed':
                    error = None
                elif kind == 'result':
                    # Older Hosts kept the CC error in the raw terminal event only.
                    error = None
                    if event.get('is_error') is True and isinstance(event.get('result'), str):
                        error = {'message': event['result'], 'status': event.get('api_error_status')}
    if isinstance(error, dict) and str(error.get('status')) in ('401', '403', '429'):
        return None
    if error and transport_interrupted(json.dumps(error)):
        return 'provider_transport'
    message=error.get('message') if isinstance(error,dict) else error
    msg_low=str(message or '').lower()
    if message and (
            'unexpected status 502 bad gateway' in msg_low
            or 'unexpected status 503' in msg_low
            or 'unexpected status 504' in msg_low
            or ('429 too many requests' in msg_low and not any(
                w in msg_low for w in ('insufficient_quota', 'usage limit', '额度不足', 'quota exceeded', 'billing')))):
        return 'provider_transport'
    if message and message.strip() in ('Incomplete response returned, reason: length',
                                     'Incomplete response returned, reason: max_output_tokens'):
        return 'output_length'
    return None


def native_retry_session(entry, interruption):
    if not interruption:
        return None
    missing_output = interruption == 'structured_output_missing'
    if missing_output and entry.get('structured_output_retry_used'):
        return None
    session = native_session(entry['evidence'])
    if session and missing_output:
        entry['structured_output_retry_used'] = True
    return session


def defer_transport_retry(entry):
    delay = min(60, 2 * entry.get('transport_retry_delay', 1))
    entry['transport_retry_delay'] = delay
    entry['transport_retry_at'] = min(entry['deadline_epoch'], time.time() + delay)
    return entry['transport_retry_at'] < entry['deadline_epoch']


def transport_retry_only(result, requeued):
    """This return kept the same research slot, with no candidate or evaluation to review."""
    return (requeued and result.get('status') == 'failed'
            and result.get('native_interruption') == 'provider_transport'
            and not result.get('candidate') and not result.get('host_evaluation')
            and not result.get('host_evaluation_error'))


class Controller:
    def __init__(self, root, config=None, resume=False, budget_parent=None):
        self.root = Path(root).resolve()
        self.processes = {}
        self.mid_process = None
        self.next_mid_poll_epoch = 0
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
            self.state = read_json(self.root / 'STATE.json')
            self.check_implementation()
            if self.state.get('status') == 'running' and (self.root / 'STOP').exists():
                (self.root / 'STOP').unlink()
                self.event('resume.cleared_stop', {'epoch': time.time()})
        else:
            if path.exists():
                raise ValueError('Existing run requires --resume; do not overwrite results')
            self.config = dict(validate(bind_startpoint(config)), started_epoch=time.time())
            if self.config['backend'] == 'native':
                for reference in self.config['native'].get('readonly_paths', []):
                    source = reference['source'] if isinstance(reference, dict) else reference
                    if self.root.is_relative_to(Path(source).resolve()):
                        raise ValueError('Readonly resource mapping would expose this run and sibling investigators')
                final=self.config.get('final_evaluation')
                if final:
                    private=[Path(p).resolve() for p in [final['evidence'],*final.get('private_paths',[])]]
                    visible=[self.config['task']['startpoint'],self.config['inputs']['p_path'],self.config['inputs']['m_path'],
                             *self.config['inputs'].get('history_paths',[]),str(self.root/'tasks'),str(self.root/'director')]
                    ws_root=self.default_gpu_workspace_root()
                    if ws_root is not None:visible.append(str(ws_root))
                    shared_root=self.shared_cache_root()
                    if shared_root is not None:visible.append(str(shared_root))
                    visible += [r['source'] if isinstance(r,dict) else r for r in self.config['native'].get('readonly_paths',[])]
                    registry=self.config.get('mcp',{}).get('resource_registry')
                    if registry:
                        resources=read_json(registry)
                        visible += [r['path'] for r in resources.get('roots',[])]
                        visible += [loc['path'] for a in resources.get('assets',[]) for loc in a.get('locations',[])]
                    if any(p.is_relative_to(Path(v).resolve()) for p in private for v in visible):
                        raise ValueError('Private final holdout must not be exposed through inputs, readonly paths or resource inventory')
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
        self._ensure_mid_quota()
        for tid, entry in self.state['tasks'].items():
            self.budget.owner_limits[tid] = entry['task']['budget']
            if entry.get('deadline_epoch'):self.budget.owner_deadlines[tid]=entry['deadline_epoch']
            self.budget.owner_workspaces[tid]=entry['workspace']
            tier = entry.get('executor_tier') or (entry.get('task') or {}).get('executor_tier')
            if tier and tier in (self.config.get('executor_tiers') or {}):
                self.budget.owner_models[tid] = self.config['executor_tiers'][tier]
        (self.root / 'live').mkdir(exist_ok=True)
        self.publish_live(force=True)

    def register_baselines(self):
        manifest=self.root/'inputs/STARTPOINT.json'
        if not self.config.get('delivery_validation') or not manifest.is_file():
            return
        for baseline in read_json(manifest).get('candidates',[]):
            receipt=baseline['evaluation'];delivery=receipt.get('delivery',{})
            if delivery.get('valid') is not True:
                continue
            tid='baseline-'+baseline['id'];folder=self.root/'candidates'/tid
            paths=freeze_candidate({'path':receipt['candidate'],'delivery_path':delivery['candidate']},folder)
            result={'status':'completed','task_id':tid,'candidate':paths,'delivery_validation':delivery,
                'evaluation':{'config':{'metric':receipt['metric'],'mode':receipt['mode'],
                    'protocol':receipt['protocol'],'receipt':baseline['host_evaluation']},
                    'results':{**receipt['results'],receipt['metric']:receipt['value']}},
                'host_evaluation':baseline['host_evaluation']}
            self.state['candidates'].append({'id':tid,'task_id':tid,'return':result,
                'source':'host_qualified_startpoint','next_plan':None,'plan_status':'not_applicable',
                'code_parent_candidate_id':None,'family':'baseline','deanchored':False,
                'inspiration_ids':[],'followups':[]})
        self.save()

    def prepare_inputs(self):
        inputs = self.root / 'inputs'
        inputs.mkdir()
        for key in ('p_path', 'm_path'):
            snapshot(self.config['inputs'][key], inputs / key)
        for i, source in enumerate(self.config['inputs'].get('history_paths', [])):
            snapshot(source, inputs / 'history' / str(i))
        snapshot(self.config['task']['startpoint'], inputs / 'startpoint')
        if self.config['inputs'].get('deanchor_startpoint'):
            snapshot(self.config['inputs']['deanchor_startpoint'], inputs / 'deanchor_startpoint')
        zoo_src = self.config['inputs'].get('zoo_path')
        if zoo_src and Path(zoo_src).is_dir():
            snapshot(zoo_src, inputs / 'zoo', workspace_copy=True)
        if self.config.get('startpoint_manifest'):
            shutil.copyfile(self.config['startpoint_manifest'], inputs / 'STARTPOINT.json')
        manifest_doc = {'root': str(inputs), 'p_path': str(inputs / 'p_path'),
            'p_entrypoint': str(inputs / 'p_path/SKILL.md'), 'm_entrypoint': str(inputs / 'm_path/INDEX.md'),
            'm_path': str(inputs / 'm_path'), 'startpoint': str(inputs / 'startpoint'),
            'history_paths': [str(inputs / 'history' / str(i)) for i, _ in enumerate(self.config['inputs'].get('history_paths', []))]}
        if (inputs / 'zoo').is_dir():
            manifest_doc['zoo_path'] = str(inputs / 'zoo')
            if (inputs / 'zoo/INDEX.md').is_file():
                manifest_doc['zoo_entrypoint'] = str(inputs / 'zoo/INDEX.md')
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
        for role in ('director', 'executor'):
            shutil.copyfile(HERE / f'{role}_role.md', inputs / f'{role}_role.md')
        implementation = self.root / 'implementation'
        implementation.mkdir()
        for name in ['director.py','director_native.py','director_budget.py','director_outcomes.py','mcp_binding.py','model_zoo.py','comp_repo.py']+(['task_api.py'] if self.config.get('solution_api') else []):
            shutil.copyfile(HERE / name, implementation / name)
        scope = (
            'all' if self.config['backend'] == 'native' and self.config.get('evaluation')
            else ('native' if self.config['backend'] == 'native'
                  else ('evaluation' if self.config.get('evaluation') else None))
        )
        if scope:
            subprocess.run(
                host_cli_command(
                    self.config['native']['host_source'],
                    'implementation-snapshot',
                    '--output', str(implementation),
                    '--scope', scope,
                    host_python=_host_python(self.config),
                ),
                check=True,
                capture_output=True,
                text=True,
            )
        preflight = self.config.get('preflight_path')
        if preflight:
            shutil.copyfile(preflight, inputs / 'PREFLIGHT.json')
        write_json(self.root / 'VERSIONS.json', {
            'code_commit': git_version(HERE.parent.parent), 'methods': {**METHOD_VERSIONS, 'P': self.config['inputs']['p_version']},
            'p_source': self.config['inputs']['p_path'], 'm_source': self.config['inputs']['m_path'],
            'p_version': self.config['inputs']['p_version'], 'm_version': self.config['inputs']['m_version'],
            'role_version': ROLE_VERSION, 'roles': ['inputs/director_role.md', 'inputs/executor_role.md'],
            'method_delivery': 'exact frozen P/M entry text inline; readonly reference paths',
            'closeout': self.config.get('closeout', {}), 'director_feedback_protocol': 'revisioned supersession/v3',
            'research_stop_policy': self.config.get('research_stop_policy', 'agent-decides'),
            'delivery_reserve_seconds': self.config.get('delivery_reserve_seconds', 0),
            'history_sources': self.config['inputs'].get('history_paths', []),
            'host_commit': git_version(self.config.get('native', {}).get('host_source', HERE)),
            'u_enabled': False, 'backend': self.config['backend']})

    def save(self):
        director = self.state.get('director')
        if director and director.get('owner'):
            self.state['director_history'][director['owner']] = dict(director)
        write_json(self.root / 'STATE.json', self.state)
        if hasattr(self, 'budget'):
            self.publish_live(force=True)

    def task_feedback(self, tid, entry):
        active = entry['status'] in ('pending', 'running', 'evaluating')
        previous = entry.get('return')
        pid = entry.get('pid')
        identity = entry.get('process_identity')
        process = self.processes.get(entry.get('owner', tid))
        alive = bool(entry['status'] == 'running' and identity and pid and process_identity(pid) == identity and
                     (process is None or process.poll() is None))
        return {'task': entry['task'], 'status': entry['status'],
            'return': None if active else previous,
            'previous_return': previous if active else None,
            'execution': {'source': 'SYSTEM_PROBE', 'native_invocation': entry.get('native_invocations', 0),
                'host_process_alive': alive if entry['status'] == 'running' else None,
                'workspace': entry['workspace'], 'workspace_exists_on_host': Path(entry['workspace']).is_dir(),
                'workspace_access': 'not_mounted_while_active' if active else 'readonly_on_next_director_turn',
                'recovery_in_progress': bool(active and previous and previous.get('native_interruption'))}}

    def publish_live(self, force=False):
        if not force and time.time() - self.last_live_publish < .5:
            return
        now=min(time.time(),self.research_deadline())
        meter=self.state.setdefault('research_capacity',{'last_epoch':self.config['started_epoch'],
            'occupied':0,'slot_seconds':0,'idle_slot_seconds':0})
        elapsed=max(0,now-meter['last_epoch']);capacity=self.config['max_executors']
        meter['slot_seconds']+=capacity*elapsed
        meter['idle_slot_seconds']+=max(0,capacity-meter['occupied'])*elapsed
        meter.update(last_epoch=now,occupied=sum(e['status'] in ('pending','running','evaluating') for e in self.state['tasks'].values()))
        meter['idle_slot_fraction']=meter['idle_slot_seconds']/meter['slot_seconds'] if meter['slot_seconds'] else None
        meter['scope']='Controller research slots: pending/running/evaluating; GPU utilization is separate'
        with self.budget.lock:
            self.budget.data['research_capacity']=dict(meter)
        folder = self.root / 'live'
        folder.mkdir(exist_ok=True)
        live_payload = {'revision': self.state['revision'], 'phase': self.state['phase'],
            'status': self.state['status'],
            'candidates': [{'task_id': row['task_id'], 'candidate': row['return']['candidate'],
                'evaluation': row['return']['evaluation'],
                'delivery_validation':row['return'].get('delivery_validation')} for row in self.state.get('candidates', [])],
            'tasks': {tid: self.task_feedback(tid, e)
                for tid, e in self.state['tasks'].items()}, 'decisions': self.state['decisions'], 'generated_epoch': time.time()}
        if self._mid_enabled():
            live_payload['mid_submissions'] = self._mid_feedback_summary()
        write_json(folder / 'STATE.json', live_payload)
        write_json(folder / 'COST.json', {**self.budget_context(), 'view_only': True,
            'ledger_source': str(self.root / 'COST.json'), 'generated_epoch': time.time()})
        self.last_live_publish = time.time()
        if self.config['budget'].get('gpu_seconds'):
            path=self.root/'control/GPU_BUDGET.json'
            ledger=read_json(path) if path.exists() else {}
            jobs=list(ledger.get('jobs',{}).values())
            with self.budget.lock:
                self.budget.data.update(gpu_seconds=None if jobs else 0,
                    gpu_job_wall_seconds=sum(job.get('charged_seconds',0) for job in jobs),
                    gpu_job_reserved_seconds=sum(job.get('reserved_seconds',0) for job in jobs),
                    gpu_job_wall_by_line={owner:{'charged_seconds':sum(j.get('charged_seconds',0) for j in jobs if j.get('owner')==owner),
                        'reserved_seconds':sum(j.get('reserved_seconds',0) for j in jobs if j.get('owner')==owner)}
                        for owner in {j.get('owner') for j in jobs}})
                self.budget.save()

    def method_entries(self):
        inputs = self.root / 'inputs'
        return {name: {'path': str(path), 'version': self.config['inputs'][version], 'content': path.read_text()}
                for name, path, version in [('P', inputs / 'p_path/SKILL.md', 'p_version'),
                                             ('M', inputs / 'm_path/INDEX.md', 'm_version')]}

    def _mid_config(self):
        value = self.config.get('mid_submissions')
        return dict(value) if isinstance(value, dict) else {}

    def _mid_enabled(self):
        return bool(self._mid_config().get('enabled'))

    def _mid_host_python(self):
        return (self.config.get('mcp', {}).get('resource_service_python')
                or self.config.get('native', {}).get('host_python')
                or sys.executable)

    def _mid_settings(self):
        cfg = self._mid_config()
        comp = cfg.get('competition') or self.config.get('mcp', {}).get('binding', {}).get('competition')
        return {**cfg, 'competition': comp, 'prefix': cfg.get('prefix') or self.root.name,
                'delivery_validation': self.config.get('delivery_validation')}

    def mid_max_slots(self):
        return int((self.state.get('mid_quota') or {}).get('max_mid', 0) or 0)

    def _ensure_mid_quota(self):
        if not self._mid_enabled():
            return {'status': 'disabled', 'max_mid': 0}
        existing = self.state.get('mid_quota')
        if isinstance(existing, dict):
            retryable = (
                existing.get('status') == 'quota_unavailable'
                and existing.get('source') in ('live_kaggle_api_error', None)
            )
            if not retryable:
                return existing
            retry_sec = float(self._mid_config().get('quota_retry_seconds', 120) or 0)
            if time.time() - float(existing.get('checked_epoch') or 0) < retry_sec:
                return existing
        settings = self._mid_settings()
        control = self.root / 'control'
        control.mkdir(exist_ok=True)
        settings_path = control / 'MID_SETTINGS.json'
        output_path = control / 'MID_QUOTA.json'
        write_json(settings_path, settings)
        host_source = Path(self.config.get('native', {}).get('host_source', ''))
        rsi_host = host_source / 'rsi-host'
        if settings.get('competition') and rsi_host.is_file():
            argv = [self._mid_host_python(), '-B', str(rsi_host), 'mid-quota',
                    '--competition', str(settings['competition']),
                    '--settings-json', str(settings_path),
                    '--output', str(output_path)]
            env_file = self.config.get('mcp', {}).get('host_environment_file')
            if env_file and Path(env_file).is_file():
                argv.extend(['--environment-file', str(env_file)])
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
            if proc.returncode == 0 and output_path.is_file():
                quota = read_json(output_path)
            else:
                quota = {'status': 'quota_unavailable', 'max_mid': 0, 'competition': settings.get('competition'),
                         'source': 'live_kaggle_api_error', 'checked_epoch': time.time(),
                         'error': (proc.stderr or proc.stdout)[-240:]}
                write_json(output_path, quota)
        else:
            mode = settings.get('mode', 'dynamic')
            if mode == 'fixed':
                if 'daily_limit' in settings:
                    daily = max(0, int(settings.get('daily_limit', 0) or 0))
                    used = max(0, int(settings.get('used_today', 0) or 0))
                    reserve = max(1, int(settings.get('reserve_final', 1) or 1))
                    avail = max(0, daily - used - reserve)
                    is_k = bool(settings.get('is_kernels_only', False))
                    if bool(settings.get('submissions_disabled', False)) or avail <= 0:
                        fixed_slots = 0
                    else:
                        cap_raw = settings.get('max_mid', settings.get('mid_cap'))
                        if cap_raw is not None:
                            cap = max(0, int(cap_raw))
                        elif is_k:
                            cap = max(1, daily // 2)
                        else:
                            cap = min(2, max(1, daily // 3))
                        fixed_slots = min(avail, cap)
                else:
                    fixed_slots = max(0, int(settings.get('max_mid', 0) or 0))
            else:
                fixed_slots = 0
            quota = {'status': 'ready' if mode == 'fixed' else 'quota_unavailable',
                     'competition': settings.get('competition'),
                     'max_mid': fixed_slots,
                     'is_kernels_only': bool(settings.get('is_kernels_only', False)),
                     'source': 'controller_fixed' if mode == 'fixed' else 'missing_host_source',
                     'checked_epoch': time.time()}
            write_json(output_path, quota)
        self.state['mid_quota'] = quota
        self.event('mid.quota_resolved', quota)
        self.save()
        return quota

    def _mid_feedback_summary(self):
        if not self._mid_enabled():
            return None
        path = self.root / 'live' / 'MID_FEEDBACK.json'
        if path.is_file():
            return read_json(path)
        max_mid = self.mid_max_slots()
        return {'schema_version': 1, 'competition': self._mid_settings().get('competition'),
                'max_mid': max_mid, 'used_mid': 0, 'remaining_mid': max_mid,
                'quota': self.state.get('mid_quota'), 'items': []}

    def _allowed_mid_roots(self, tid, entry):
        roots = []
        for raw in (
            entry.get('workspace'),
            self.root / 'tasks' / tid / 'workspace',
            self.root / 'candidates',
            self.root / 'evaluations',
        ):
            if raw:
                p = Path(raw).resolve()
                if p not in roots:
                    roots.append(p)
        return roots

    @staticmethod
    def _normalize_mid_candidate_id(raw_cand_str, tid, sub_csv):
        generic_dirs = {'', '.', 'candidate', 'candidates', 'workspace', 'ws', 'output', 'outputs', tid}
        text = str(raw_cand_str or '').strip()
        if ('/' in text or text.lower().endswith(('.csv', '.parquet'))) and not text.endswith(':'):
            p = Path(text)
            text = p.parent.name if p.parent.name not in generic_dirs else p.stem
        if not text and isinstance(sub_csv, str) and sub_csv:
            p = Path(sub_csv)
            text = p.parent.name if p.parent.name not in generic_dirs else p.stem
        text = re.sub(r'[^A-Za-z0-9._-]+', '-', text).lstrip('._-')
        text = text[:64].rstrip('._-')
        if not text or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', text):
            return None
        return text

    def queue_director_mid(self, spec):
        if not self._mid_enabled() or self.mid_max_slots() < 1:
            raise ValueError('This task has no authorized MID submission slots')
        if not isinstance(spec, dict):
            raise ValueError('mid_submit must be an object')
        tid = spec.get('task_id')
        if not isinstance(tid, str) or tid not in self.state['tasks']:
            raise ValueError('mid_submit requires a known task_id')
        entry = self.state['tasks'][tid]
        ws = Path(entry['workspace']).resolve()
        roots = self._allowed_mid_roots(tid, entry)

        raw_cand = spec.get('candidate')
        sub_csv = spec.get('submission_csv')
        raw_cand_str = ''
        if isinstance(raw_cand, dict):
            raw_cand_str = str(raw_cand.get('id') or raw_cand.get('candidate') or '').strip()
            if not sub_csv:
                sub_csv = raw_cand.get('delivery_path') or raw_cand.get('submission_csv') or raw_cand.get('path')
        elif isinstance(raw_cand, str):
            raw_cand_str = raw_cand.strip()
            if not sub_csv and ('/' in raw_cand_str or raw_cand_str.lower().endswith(('.csv', '.parquet'))):
                sub_csv = raw_cand_str
        else:
            raise ValueError('mid_submit requires a short candidate identifier')

        cand = self._normalize_mid_candidate_id(raw_cand_str, tid, sub_csv)
        if not cand:
            raise ValueError('mid_submit requires a short candidate identifier')

        def _pick_owned_test_file(raw_path):
            if not isinstance(raw_path, str) or not raw_path:
                return None
            p = Path(raw_path)
            p = (ws / p).resolve() if not p.is_absolute() else p.resolve()
            if not p.is_file() or not any(p.is_relative_to(r) for r in roots):
                return None
            if 'oof' in p.name.lower():
                return None
            return str(p)

        if not sub_csv:
            ret = entry.get('return') or {}
            dv = ret.get('delivery_validation') or {}
            if dv.get('valid') is not False:
                sub_csv = _pick_owned_test_file(dv.get('candidate'))
            if not sub_csv and isinstance(ret.get('candidate'), dict):
                sub_csv = _pick_owned_test_file(ret['candidate'].get('delivery_path'))
            if not sub_csv:
                matched_records = [
                    r for r in reversed(self.state.get('candidates') or [])
                    if r.get('id') in (raw_cand_str, cand) or raw_cand_str.replace('-', ':') == r.get('id')
                ]
                if not matched_records:
                    matched_records = [r for r in reversed(self.state.get('candidates') or []) if r.get('task_id') == tid]
                for rec in matched_records:
                    c_ret = rec.get('return') or {}
                    c_dv = c_ret.get('delivery_validation') or {}
                    c_obj = c_ret.get('candidate') if isinstance(c_ret.get('candidate'), dict) else {}
                    for candidate_raw in (
                        c_dv.get('candidate') if c_dv.get('valid') is not False else None,
                        c_obj.get('delivery_path'),
                        c_obj.get('path'),
                    ):
                        picked = _pick_owned_test_file(candidate_raw)
                        if picked:
                            sub_csv = picked
                            break
                    if sub_csv:
                        break
            if not sub_csv and isinstance(ret.get('candidate'), dict):
                sub_csv = _pick_owned_test_file(ret['candidate'].get('path'))
            if not sub_csv:
                art_candidates = []
                for art in (ret.get('artifacts') or []):
                    if isinstance(art, str) and art.lower().endswith(('.csv', '.parquet')):
                        picked = _pick_owned_test_file(art)
                        if picked:
                            name_l = Path(picked).name.lower()
                            priority = 0 if ('sub' in name_l or 'deliver' in name_l) else 1
                            art_candidates.append((priority, picked))
                if art_candidates:
                    art_candidates.sort(key=lambda item: item[0])
                    sub_csv = art_candidates[0][1]

        if not isinstance(sub_csv, str) or not sub_csv:
            raise ValueError('mid_submit requires submission_csv or a delivery-validated candidate')
        resolved_sub = Path(sub_csv)
        resolved_sub = (ws / resolved_sub).resolve() if not resolved_sub.is_absolute() else resolved_sub.resolve()
        if not resolved_sub.is_file() or not any(resolved_sub.is_relative_to(r) for r in roots):
            raise ValueError('mid_submit submission_csv must exist inside the task workspace')
        bundle_raw = spec.get('bundle_dir', '')
        bundle_val = ''
        if isinstance(bundle_raw, str) and bundle_raw:
            resolved_bundle = Path(bundle_raw)
            resolved_bundle = (ws / resolved_bundle).resolve() if not resolved_bundle.is_absolute() else resolved_bundle.resolve()
            if not resolved_bundle.is_dir() or not any(resolved_bundle.is_relative_to(r) for r in roots):
                raise ValueError('mid_submit bundle_dir must exist inside the task workspace')
            bundle_val = str(resolved_bundle)
        req_path = self.root / 'control' / 'mid-director-requests' / (cand + '.json')
        payload = {
            'task_id': tid, 'workspace': str(ws), 'candidate': cand,
            'submission_csv': str(resolved_sub),
            'bundle_dir': bundle_val,
            'replay_argv': list(spec.get('replay_argv') or []),
            'replay_gpu_mib': int(spec.get('replay_gpu_mib', 0) or 0),
            'development_evidence': list(spec.get('development_evidence') or []),
            'source_references': list(spec.get('source_references') or []),
        }
        if req_path.exists() and read_json(req_path) != payload:
            raise ValueError('MID is already staged for this candidate')
        write_json(req_path, payload)
        self.next_mid_poll_epoch = 0

    def _has_pending_mid_work(self):
        ledger_path = self.root / 'control' / 'MID_LEDGER.json'
        ledger = read_json(ledger_path) if ledger_path.is_file() else {}
        items = ledger.get('items') or {}
        if any(row.get('phase') not in ('scored', 'failed', 'rejected_quota') for row in items.values()):
            return True, False
        dir_req = self.root / 'control' / 'mid-director-requests'
        if dir_req.is_dir():
            for path in dir_req.glob('*.json'):
                payload = read_json(path)
                key = f"{payload.get('task_id')}::{payload.get('candidate') or path.stem}"
                if key not in items:
                    return True, True
        for tid, entry in self.state['tasks'].items():
            ws = Path(entry['workspace'])
            if (ws / 'MID.json').is_file():
                payload = read_json(ws / 'MID.json')
                cand = payload.get('candidate')
                if cand and f'{tid}::{cand}' not in items:
                    return True, True
            req_dir = ws / 'control' / 'mid-requests'
            if req_dir.is_dir():
                for path in req_dir.glob('*.json'):
                    payload = read_json(path)
                    cand = payload.get('candidate') or path.stem
                    if f'{tid}::{cand}' not in items:
                        return True, True
        return False, False

    def poll_mid_publisher(self):
        if not self._mid_enabled():
            return
        if self.mid_max_slots() < 1:
            quota_state = self.state.get('mid_quota') or {}
            if (quota_state.get('status') == 'quota_unavailable'
                    and quota_state.get('source') in ('live_kaggle_api_error', None)
                    and time.time() < self.config['budget']['deadline_epoch']):
                retry_sec = float(self._mid_config().get('quota_retry_seconds', 120) or 0)
                if time.time() - float(quota_state.get('checked_epoch') or 0) >= retry_sec:
                    self._ensure_mid_quota()
                    if self.mid_max_slots() >= 1:
                        fb_path = self.root / 'live' / 'MID_FEEDBACK.json'
                        if not fb_path.is_file():
                            write_json(fb_path, self._mid_feedback_summary())
                        self.state['revision'] += 1
                        self.save()
                    else:
                        return
                else:
                    return
            else:
                return
        if self.mid_process is not None:
            if self.mid_process.poll() is None:
                return
            self.mid_process = None
            fb_path = self.root / 'live' / 'MID_FEEDBACK.json'
            if fb_path.is_file():
                fb = read_json(fb_path)
                seen = self.state.setdefault('mid_seen_terminal', {})
                changed = []
                for row in fb.get('items', []):
                    phase = row.get('phase')
                    if phase in ('scored', 'failed', 'rejected_quota'):
                        key = f"{row.get('task_id')}::{row.get('candidate')}"
                        snap = {'phase': phase, 'public_score': row.get('public_score'), 'error': row.get('error')}
                        if seen.get(key) != snap:
                            seen[key] = snap
                            changed.append({'key': key, **snap})
                if changed:
                    self.event('mid.feedback', {'updates': changed})
                    self.state['revision'] += 1
                    self.save()
            return
        has_work, has_new = self._has_pending_mid_work()
        if not has_work:
            return
        if not has_new and time.time() < self.next_mid_poll_epoch:
            return
        if time.time() >= self.config['budget']['deadline_epoch']:
            return
        host_source = Path(self.config.get('native', {}).get('host_source', ''))
        rsi_host = host_source / 'rsi-host'
        if not rsi_host.is_file():
            return
        control = self.root / 'control'
        control.mkdir(exist_ok=True)
        settings_path = control / 'MID_SETTINGS.json'
        workspaces_path = control / 'MID_WORKSPACES.json'
        quota_path = control / 'MID_QUOTA.json'
        write_json(settings_path, self._mid_settings())
        write_json(workspaces_path, {tid: e['workspace'] for tid, e in self.state['tasks'].items() if Path(e['workspace']).is_dir()})
        if self.state.get('mid_quota'):
            write_json(quota_path, self.state['mid_quota'])
        log_path = control / 'mid-step.log'
        argv = [self._mid_host_python(), '-B', str(rsi_host), 'mid-step',
                '--run-dir', str(self.root), '--settings-json', str(settings_path),
                '--workspaces-json', str(workspaces_path),
                '--deadline-epoch', str(self.config['budget']['deadline_epoch'])]
        if quota_path.is_file():
            argv.extend(['--quota-json', str(quota_path)])
        env_file = self.config.get('mcp', {}).get('host_environment_file')
        if env_file and Path(env_file).is_file():
            argv.extend(['--environment-file', str(env_file)])
        with log_path.open('a') as log:
            self.mid_process = subprocess.Popen(argv, stdout=log, stderr=log, start_new_session=True)
        poll_interval = float(self._mid_config().get('poll_interval_seconds', 20))
        self.next_mid_poll_epoch = time.time() + max(0.5, poll_interval)

    def event(self, name, value):
        with (self.root / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps({'epoch': time.time(), 'type': name, **value}, ensure_ascii=False) + '\n')

    def default_gpu_workspace_root(self):
        explicit = self.config.get('native', {}).get('workspace_root')
        if explicit:
            return Path(explicit)
        if not self.config['budget'].get('gpu_seconds', 0):
            return None
        env_file = self.config.get('mcp', {}).get('host_environment_file')
        if env_file and Path(env_file).is_file():
            host_env = read_json(env_file)
            if str(host_env.get('RSI_GPU_SHARED_WORKSPACE', '')).lower() in ('1', 'true', 'yes', 'on') and host_env.get('RSI_REMOTE_LOCAL_BASE'):
                return Path(host_env['RSI_REMOTE_LOCAL_BASE']) / 'workspaces'
            pools = host_env.get('RSI_GPU_REMOTE_POOLS')
            if isinstance(pools, str):
                try:
                    pools = json.loads(pools)
                except ValueError:
                    pools = None
            if isinstance(pools, dict):
                local_bases = {str(Path(cfg['local_base'])) for cfg in pools.values()
                               if isinstance(cfg, dict) and cfg.get('shared_workspace') and cfg.get('local_base')}
                if len(local_bases) == 1:
                    return Path(next(iter(local_bases))) / 'workspaces'
        return self.root / 'gpu-workspaces'

    def shared_cache_root(self):
        if self.config['condition'] == 'I':
            return None
        ws_root = self.default_gpu_workspace_root()
        return (Path(ws_root).parent / 'shared-cache') if ws_root is not None else (self.root / 'shared-cache')

    def dispatch(self, task):
        if not isinstance(task, dict) or not TASK_FIELDS <= task.keys() or not isinstance(task.get('budget'), dict):
            raise ValueError('Incomplete task contract')
        if not isinstance(task.get('startpoint'), str) or not task['startpoint']:
            raise ValueError('Task startpoint must be a path string')
        tid = task['id']
        if not isinstance(tid, str) or not tid or tid.startswith('director-') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in tid):
            raise ValueError('Use a simple task id')
        old = self.state['tasks'].get(tid)
        if old:
            if old['task'] != task:
                raise ValueError('Task id already identifies different work')
            return  # Repeated report/decision cannot silently restart an executor.
        if self.config['condition'] == 'D' and (self.state['phase'] == 'closeout' or self.budget.closeout_active()):
            raise ValueError('Closeout reserve: new research dispatch is closed')
        occupied = sum(e['status'] in ('pending', 'running', 'evaluating') for e in self.state['tasks'].values())
        if occupied >= self.config['max_executors']:
            raise ValueError('Active executor limit reached')
        line=task.get('line_id',tid)
        if any(e['status'] in ('pending','running','evaluating') and e['task'].get('line_id',e['task']['id'])==line
               for e in self.state['tasks'].values()):
            raise ValueError('An active hypothesis line already exists; continue it rather than opening a parallel duplicate')
        if not positive(task['budget'].get('seconds')):
            raise ValueError('Every executor needs a bounded allocation within the parent deadline')
        if 'api_usd_cap' in task['budget']:
            raise ValueError('Use task.budget.api_usd_limit for the enforced per-line API dollar allocation; api_usd_cap is not a budget field')
        if self.config['backend']=='native' and task['budget'].get('api_usd_limit')==0:
            raise ValueError('A native Executor needs API dollars for its control model even when it uses no solution API. Set a positive api_usd_limit or omit it to share the group budget; zero prevents the Executor from thinking')
        for key in ('model_requests', 'request_bytes'):
            limit = task['budget'].get(key)
            total = self.config['budget'].get(key)
            if limit is not None and (total is None or type(limit) is not int or limit <= 0 or limit > total):
                raise ValueError('Executor allocation exceeds the whole-system budget: ' + key)
            if self.config['condition'] == 'I' and total is not None and limit != total // self.config['max_executors']:
                raise ValueError('I instances require fixed equal request/byte allocations without transfer')
        if task['budget'].get('api_usd_limit') is not None and self.config['budget'].get('api_usd_limit') is None:
            raise ValueError('Time-only runs allocate seconds, not per-line API dollars')
        if self.budget.api_enabled:
            total=self.config['budget'].get('api_usd_limit')
            dollars=task['budget'].get('api_usd_limit')
            if self.config['condition']=='I' and total is not None:
                share=total/self.config['max_executors']
                if dollars is not None and dollars!=share:
                    raise ValueError('I instances require fixed equal API dollar allocations without transfer')
                task['budget']['api_usd_limit']=share
            elif dollars is not None and (type(dollars) not in (int,float) or not math.isfinite(dollars) or
                                          dollars<0 or (total is not None and dollars>total)):
                raise ValueError('Executor API dollar allocation exceeds the shared budget')
        gpu_total=self.config['budget'].get('gpu_seconds',0)
        gpu_limit=task['budget'].get('gpu_seconds')
        if gpu_limit is not None and (type(gpu_limit) is not int or not 0 <= gpu_limit <= gpu_total):
            raise ValueError('Executor GPU allocation exceeds the group budget')
        if self.config['condition']=='I' and gpu_limit is not None and gpu_limit!=gpu_total//self.config['max_executors']:
            raise ValueError('I instances require fixed equal GPU allocations without transfer')
        common = (self.root / 'inputs/startpoint').resolve()
        allowed = {str(Path(self.config['task']['startpoint']).resolve()): common, str(common): common}
        if self.config['condition'] != 'I':
            zoo_snap = (self.root / 'inputs/zoo').resolve()
            zoo_orig = Path(self.config['inputs']['zoo_path']).resolve() if self.config['inputs'].get('zoo_path') else None
            if (zoo_snap / 'INDEX.json').is_file():
                try:
                    for fam in read_json(zoo_snap / 'INDEX.json').get('families', []):
                        ws_rel = fam.get('workspace_rel')
                        if not ws_rel:
                            continue
                        snap_ws = (zoo_snap / ws_rel).resolve()
                        if snap_ws.is_dir():
                            allowed[str(snap_ws)] = snap_ws
                            if zoo_orig is not None:
                                allowed[str((zoo_orig / ws_rel).resolve())] = snap_ws
                except (OSError, ValueError, TypeError):
                    pass
        candidate_by_source = {}
        # A new route can start from the common baseline, a returned artifact, or a terminal line's workspace.
        for t_id, t_entry in self.state['tasks'].items():
            if self.config['condition'] == 'I' and t_id != tid:
                continue
            ws = Path(t_entry['workspace']).resolve()
            if t_entry.get('status') in TERMINAL and ws.is_dir():
                allowed[str(ws)] = ws
            result = t_entry.get('return') or {}
            cand = result.get('candidate')
            if isinstance(cand, dict) and cand.get('path'):
                c_dir = Path(cand['path']).resolve().parent
                orig_dir = Path(cand['original_path']).resolve().parent if cand.get('original_path') else None
                target_dir = ws if ws.is_dir() else (orig_dir if orig_dir and orig_dir.is_dir() else c_dir)
                allowed[str(c_dir)] = target_dir
                if orig_dir:
                    allowed[str(orig_dir)] = target_dir
        for record in self.state.get('candidates', []):
            if self.config['condition'] == 'I' and record['task_id'] != tid:
                continue
            cand = (record.get('return') or {}).get('candidate')
            if not isinstance(cand, dict) or not cand.get('path'):
                continue
            c_dir = Path(cand['path']).resolve().parent
            orig_dir = Path(cand['original_path']).resolve().parent if cand.get('original_path') else None
            t_entry = self.state['tasks'].get(record['task_id'])
            ws = Path(t_entry['workspace']).resolve() if t_entry else None
            if record.get('source') == 'host_qualified_startpoint':
                target_dir = common
            else:
                target_dir = ws if ws and ws.is_dir() else (orig_dir if orig_dir and orig_dir.is_dir() else c_dir)
            allowed[str(c_dir)] = target_dir
            if orig_dir:
                allowed[str(orig_dir)] = target_dir
            if record.get('id'):
                for key in (str(c_dir), str(orig_dir) if orig_dir else None, str(ws) if ws else None):
                    if key and key not in (str(common), str(Path(self.config['task']['startpoint']).resolve())):
                        candidate_by_source[key] = record['id']
        source = str(Path(task['startpoint']).resolve())
        if source not in allowed:
            raise ValueError('Startpoint is not a common input or an explicitly returned candidate directory')
        resolved_source = allowed[source]
        tier = task.get('executor_tier')
        tiers = self.config.get('executor_tiers') or {}
        if tier is not None:
            if not isinstance(tier, str) or tier not in tiers:
                raise ValueError('Unknown executor_tier: ' + str(tier))
        deanchor = bool(task.get('deanchor', False))
        raw_inspirations = task.get('inspiration_ids') or []
        if not isinstance(raw_inspirations, list) or any(not isinstance(cid, str) or not cid for cid in raw_inspirations):
            raise ValueError('inspiration_ids must be a list of candidate ids')
        insp_ids = list(dict.fromkeys(raw_inspirations))
        if insp_ids:
            if self.config['condition'] == 'I':
                raise ValueError('Condition I forbids cross-instance inspiration_ids')
            known_ids = {r.get('id') for r in self.state.get('candidates', []) if r.get('id')}
            missing = [cid for cid in insp_ids if cid not in known_ids]
            if missing:
                raise ValueError('Unknown inspiration candidate_id: ' + ', '.join(missing))
        deanchor_sp = (self.root / 'inputs/deanchor_startpoint').resolve()
        if deanchor and resolved_source == common and deanchor_sp.is_dir():
            resolved_source = deanchor_sp
        family = task.get('family') if isinstance(task.get('family'), str) and task.get('family') else (task.get('line_id') or tid)
        entry = {'task': task, 'status': 'pending', 'source': str(resolved_source),
                 'workspace_copy': resolved_source not in (common, deanchor_sp),
                 'executor_tier': tier, 'family': family, 'deanchor': deanchor, 'inspiration_ids': insp_ids,
                 'session': str(uuid.uuid4()), 'workspace': str(self.root / 'tasks' / tid / 'workspace')}
        parent_id = candidate_by_source.get(source)
        if parent_id:
            entry['inherited_candidate_id'] = parent_id
            entry['plan_followup_candidate_id'] = parent_id
        if task.get('followup_candidate_id'):
            followup=next((r for r in self.state.get('candidates',[]) if r.get('id')==task['followup_candidate_id']),None)
            if followup is None or (self.config['condition']=='I' and followup['task_id']!=tid):
                raise ValueError('Plan followup must identify an accessible saved candidate')
            entry['plan_followup_candidate_id']=followup['id']
        workspace_root = self.default_gpu_workspace_root()
        if workspace_root:
            # Reuse the session UUID: remote IDs stay unique, lowercase and
            # bounded even when the run/task names contain capitals or '_'.
            name=tid[:24].lower().replace('_','-')+'-'+entry['session']
            entry['workspace'] = str(Path(workspace_root) / name)
        occupied_slots = {e.get('cpu_slot') for e in self.state['tasks'].values() if e['status'] in ('pending', 'running', 'evaluating')}
        entry['cpu_slot'] = next(slot for slot in range(self.config['max_executors']) if slot not in occupied_slots)
        self.state['tasks'][tid] = entry
        self.budget.owner_limits[tid] = task['budget']
        if tier:
            self.budget.owner_models[tid] = tiers[tier]
        self.save()  # Ownership is durable before launching anything.
        self.event('dispatch', {'task': task})

    def _resolve_model_cfg(self, role, entry):
        if role == 'director':
            return self.config.get('director_model') or self.config['model']
        tier = entry.get('executor_tier') or (entry.get('task') or {}).get('executor_tier')
        tiers = self.config.get('executor_tiers') or {}
        if tier and tier in tiers:
            return tiers[tier]
        return self.config['model']

    def _archive_children_counts(self):
        counts = {}
        for t_id, t_entry in self.state.get('tasks', {}).items():
            parents = set()
            for key in ('inherited_candidate_id', 'plan_followup_candidate_id'):
                pid = t_entry.get(key)
                if pid and not pid.startswith(t_id + ':'):
                    parents.add(pid)
            for pid in parents:
                counts[pid] = counts.get(pid, 0) + 1
        return counts

    def _inspiration_records(self, inspiration_ids):
        records = []
        by_id = {r.get('id'): r for r in self.state.get('candidates', []) if r.get('id')}
        for cid in inspiration_ids or []:
            rec = by_id.get(cid)
            if not rec:
                continue
            compact = self.compact_return(rec.get('return')) or {}
            cand = compact.get('candidate') or {}
            t_entry = self.state['tasks'].get(rec['task_id'])
            ws = (t_entry['workspace'] if t_entry and t_entry.get('status') in TERMINAL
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

    def role_mcp_config(self, owner, role, entry):
        config=copy.deepcopy(self.config)
        total=config['budget'].get('gpu_seconds',0)
        if total:
            if role=='director':limit=0
            elif config['condition']=='I':limit=total//config['max_executors']
            else:limit=entry['task']['budget'].get('gpu_seconds',total if config['condition']=='S' else 0)
            config['mcp']['binding'].update(gpu_budget_path=str(self.root/'control/GPU_BUDGET.json'),
                gpu_budget_owner='director' if role=='director' else owner,gpu_owner_seconds_budget=limit)
            if config['condition']=='I':
                binding=config['mcp']['binding']
                for group_key,owner_key in [('gpu_job_threads_budget','gpu_owner_threads_budget'),('gpu_job_memory_gib_budget','gpu_owner_memory_gib_budget')]:
                    if group_key in binding:binding[owner_key]=binding[group_key]//config['max_executors']
        return config

    def start(self, owner, role, workspace, prompt, output, entry, fixture=None):
        invocation = entry.get('native_invocations', 0) + 1
        entry['native_invocations'] = invocation
        evidence = self.root / 'native' / owner
        if invocation > 1:
            evidence = evidence / ('round-' + str(invocation))
        evidence.mkdir(parents=True, exist_ok=True)
        deanchor = role == 'executor' and bool(entry.get('deanchor'))
        task_native = copy.deepcopy(self.config.get('native', {}))
        if 'readonly_paths' in task_native:
            filtered_ro = []
            for item in task_native.get('readonly_paths', []):
                if deanchor and isinstance(item, dict) and item.get('anchor'):
                    continue
                filtered_ro.append({k: v for k, v in item.items() if k != 'anchor'} if isinstance(item, dict) else item)
            task_native['readonly_paths'] = filtered_ro
        if deanchor:
            inputs_dir = self.root / 'inputs'
            base_readonly = [
                str(p) for p in (
                    inputs_dir / 'p_path', inputs_dir / 'm_path', inputs_dir / 'startpoint',
                    inputs_dir / 'deanchor_startpoint', inputs_dir / 'manifest.json',
                    inputs_dir / 'STARTPOINT.json', inputs_dir / 'executor_role.md',
                ) if p.exists()
            ]
        else:
            base_readonly = [str(self.root / 'inputs')]
        spec = {'backend': self.config['backend'], 'owner': owner, 'role': role,
                'workspace': str(workspace), 'output': str(output), 'evidence': str(evidence),
                'session': entry['session'],
                'model': self._resolve_model_cfg(role, entry)['name'],
                'resume': entry.get('resume', False),
                'cpu_slot': entry.get('cpu_slot', 0),
                'native': task_native, 'prompt': prompt,
                'gateway_port': self.gateway_port, 'max_output_tokens': self.config['budget']['max_output_tokens'],
                'deadline_epoch': entry['deadline_epoch'], 'readonly': base_readonly,
                'fixture': fixture}
        if self.config['backend'] == 'native' and not entry.get('delivery_only'):
            spec['expected_host_commit'] = read_json(self.root / 'VERSIONS.json')['host_commit']
            connection = prepare_mcp(workspace, self.role_mcp_config(owner,role,entry), entry['deadline_epoch'], self.config['native']['host_source'])
            entry['deadline_epoch'] = connection.pop('effective_deadline_epoch', entry['deadline_epoch'])
            spec['deadline_epoch'] = entry['deadline_epoch']
            spec.update(connection)
        if role == 'executor' and self.config['backend'] == 'native':
            host = Path(self.config['native']['host_source'])
            # Expose helper paths reported by the Host snapshot, never hardcoded internal directories.
            snapshot = self.root / 'implementation/HOST_IMPLEMENTATION.json'
            if snapshot.is_file():
                spec['readonly'] += [
                    p for p in read_json(snapshot).get('readonly_helper_paths', []) if Path(p).exists()
                ]
            elif (host / 'rsi-host').exists():
                spec['readonly'].append(str(host / 'rsi-host'))
        if role == 'director' or (self.config['condition']=='D' and not deanchor):
            spec['readonly'] += [e['workspace'] for e in self.state['tasks'].values()
                                 if e['status'] in TERMINAL and Path(e['workspace']).exists()]
        if role == 'director':
            spec['readonly'].append(str(self.root / 'live'))
            spec['readonly'] += [e['evidence'] for e in self.state['tasks'].values()
                                 if e['status'] in TERMINAL and e.get('evidence') and Path(e['evidence']).exists()]
            if (self.root / 'evaluations').exists():
                spec['readonly'].append(str(self.root / 'evaluations'))
            if (self.root / 'candidates').exists():
                spec['readonly'].append(str(self.root / 'candidates'))
        else:
            insp_ids = set(entry.get('inspiration_ids') or [])
            mounted_ids = {entry.get('inherited_candidate_id'), entry.get('plan_followup_candidate_id'), *insp_ids}
            for record in self.state['candidates']:
                cand = (record.get('return') or {}).get('candidate')
                if not isinstance(cand, dict) or not cand.get('path'):
                    continue
                if record['task_id'] == owner or (self.config['condition'] == 'D' and record.get('id') in mounted_ids):
                    parent = Path(cand['path']).parent
                    if parent.exists() and not parent.is_relative_to(Path(workspace)):
                        spec['readonly'].append(str(parent))
                    if record.get('id') in insp_ids:
                        src_entry = self.state['tasks'].get(record['task_id'])
                        if src_entry and src_entry.get('status') in TERMINAL and Path(src_entry['workspace']).exists():
                            src_ws = Path(src_entry['workspace'])
                            if not src_ws.is_relative_to(Path(workspace)):
                                spec['readonly'].append(str(src_ws))
            spec['readonly'] = list(dict.fromkeys(spec['readonly']))
        write_json(evidence / 'SPEC.json', spec)
        self.budget.owner_phases[owner] = entry.get('phase', 'research')
        self.budget.owner_deadlines[owner]=entry['deadline_epoch']
        self.budget.owner_workspaces[owner]=str(workspace)
        command = [sys.executable, '-m', 'rsi_agent.director_native', str(evidence / 'SPEC.json')]
        with (evidence / 'helper.log').open('a') as log:
            process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
        entry.update(pid=process.pid, process_identity=process_identity(process.pid), status='running',
                     owner=owner, output=str(output), evidence=str(evidence), backend=self.config['backend'],
                     host_source=self.config.get('native', {}).get('host_source'),
                     host_python=_host_python(self.config))
        self.processes[owner] = process
        self.save()

    def start_pending(self):
        native = self.config.get('native', {})
        for tid, entry in self.state['tasks'].items():
            if entry['status'] != 'pending':
                continue
            if 'transport_retry_at' in entry:
                now = time.time()
                if now >= entry['deadline_epoch'] or tid in self.budget.denied_owners or self.budget.exhausted():
                    why = 'allocation_deadline' if now >= entry['deadline_epoch'] else 'model_allocation_exhausted'
                    self.finish_return(tid, entry, failure(tid, why, 'budget_exhausted'))
                    continue
                if now < entry['transport_retry_at']:
                    continue
                entry.pop('transport_retry_at')
            work = Path(entry['workspace'])
            try:
                snapshot(entry['source'], work, workspace_copy=entry.get('workspace_copy', False))
            except ValueError as error:
                self.finish_return(tid, entry, failure(tid, str(error)))
                continue
            binding = self.config.get('mcp', {}).get('binding', {})
            gpu_mib = binding.get('gpu_mib', 0)
            mid_slots = self.mid_max_slots()
            if gpu_mib or mid_slots > 0:
                divisor = self.config['max_executors'] if self.config['condition'] == 'I' else 1
                gpu_threads = binding.get('gpu_job_threads', native.get('gpu_threads',
                    binding['gpu_job_threads_budget'] // divisor if 'gpu_job_threads_budget' in binding else 16))
                gpu_memory = binding.get('gpu_job_memory_gib', native.get('gpu_memory_gib',
                    binding['gpu_job_memory_gib_budget'] // divisor if 'gpu_job_memory_gib_budget' in binding else 128))
                write_json(work/'control/JOB.json', {'resource_owner': work.name,
                    'threads': max(1, gpu_threads), 'memory_gib': max(1, gpu_memory),
                    'cpu_slot': native.get('gpu_cpu_slot'),
                    'gpu_mib': gpu_mib,
                    'gpu_host': binding.get('gpu_host'), 'max_mid': mid_slots, 'max_final': 0})
                data = native.get('data_path')
                if data and not (work/'data').exists():
                    (work/'data').symlink_to(Path(data).resolve(), target_is_directory=True)
            write_json(work / 'TASK.json', entry['task'])
            entry.setdefault('deadline_epoch', min(self.research_deadline(),
                                                  time.time() + entry['task']['budget']['seconds']))
            if self.config['condition'] == 'D' and self.config.get('closeout', {}).get('seconds', 0):
                entry['deadline_epoch'] = min(entry['deadline_epoch'], self.config['budget']['deadline_epoch'] - self.config['closeout']['seconds'])
            inputs_view = read_json(self.root / 'inputs/manifest.json')
            if entry.get('deanchor'):
                inputs_view = {**inputs_view, 'history_paths': []}
            context = {'task': entry['task'], 'global_task': self.config['task'],
                       'inputs': inputs_view, 'execution_startpoint': str(work),
                       'deanchor': bool(entry.get('deanchor', False)),
                       'inspirations': self._inspiration_records(entry.get('inspiration_ids')),
                       'return_path': str(work / 'RETURN.json'), 'remaining_budget': self.budget_context(),
                       'frozen_method_entries': self.method_entries(),
                       'previous_checkpoint': entry.get('return') if entry.get('resume_pending') else None,
                       'continuation_instruction': {
                           'output_length': '上次回复达到单次输出上限而截断。先核对已有文件和作业，不重做已完成工作；把较长代码与返回拆成小段保存，收尾时先用脚本写精简RETURN.json（控制在2KB内）并缩短最终回复推理与正文，再继续。原输出上限、截止和请求总额不变。',
                           'structured_output_missing': '上次回传为空。核对已有文件和作业回执，写入完整的 RETURN.json，再用简短 JSON 回传。本次只补交，沿用原截止和预算。',
                       }.get(entry.get('return', {}).get('native_interruption')),
                       'research_stop_policy': self.config.get('research_stop_policy', 'agent-decides'),
                       'delivery_only': entry.get('delivery_only',False),
                       'delivery_instruction': ('只收尾：先核对现有文件、候选与后台作业回执，明确返回已有最好有效候选及未完成事项。不要开展新实验、训练或额外资源作业。本回合只使用文件工具。' if entry.get('delivery_only') else None),
                       'deadline_epoch': entry['deadline_epoch'], 'condition': self.config['condition']}
            if self._mid_enabled():
                context['mid_submissions'] = self._mid_feedback_summary()
            shared_root = None if (work / 'control/SKILL_BINDING.json').is_file() else self.shared_cache_root()
            if shared_root is not None:
                shared_root.mkdir(parents=True, exist_ok=True)
                shared_str = str(shared_root.resolve())
                (work / 'control').mkdir(parents=True, exist_ok=True)
                mounts_path = work / 'control/RESOURCE_MOUNTS.json'
                mounts = read_json(mounts_path) if mounts_path.is_file() else []
                if not any((m['source'] if isinstance(m, dict) else m) == shared_str for m in mounts):
                    mounts.append(shared_str)
                    write_json(mounts_path, mounts)
                manifests_dir = shared_root / '.manifests'
                available = ([read_json(p) for p in sorted(manifests_dir.glob('*.json'))]
                             if manifests_dir.is_dir() else [])
                context['shared_cache'] = {
                    'path': shared_str,
                    'available': available,
                    'publish_field': 'RETURN.json -> shared_artifacts: [{"name": "...", "path": "relative/path"}]',
                    'scope': 'Run-level read-only cache mounted across native and GPU workers; declare reusable >=64MiB feature dirs in RETURN.json shared_artifacts instead of duplicating per workspace.',
                }
            if self.config['backend'] == 'native':
                context['save_candidate'] = {
                    'command':['python3','-B',str(Path(native['host_source'])/'rsi-host'),
                               'save-candidate','--request','SAVE.json'],
                    'request':{'workspace':str(work),'task_id':tid,
                               'candidate':'DEVELOPMENT_PREDICTIONS','delivery_path':'COMPLETE_DELIVERY_DIRECTORY',
                               'action':'checkpoint'},
                    'scope':'Register existing outputs at the end of the prediction script; Host scoring/qualification still required.'}
            if self.config.get('solution_api'):
                context['task_inference_api']={'virtual_base':'http://model.rsi/task-api',
                    'guide':self.config['solution_api'].get('guide'),
                    'purpose':'Task sample prediction/data generation only; report a forecast first, costs separate from control calls; final output must remain offline.'}
            if context['previous_checkpoint'] is None and entry.get('plan_followup_candidate_id'):
                parent=next(r for r in self.state['candidates'] if r.get('id')==entry['plan_followup_candidate_id'])
                context['previous_checkpoint']=parent['return']
            # I never receives other investigators' current findings or per-role metadata.
            if self.config['condition'] == 'I':
                own = [r for r in self.budget.data['requests'] if r['owner'] == tid]
                context['remaining_budget'] = {'allocation': entry['task']['budget'],
                    'spent': {'model_requests': len(own), 'request_bytes': sum(r['request_bytes'] for r in own)},
                    'deadline_epoch': entry['deadline_epoch'],
                    'seconds': max(0, entry['deadline_epoch'] - time.time())}
            if context['previous_checkpoint'] is not None:
                context['previous_checkpoint']={**context['previous_checkpoint'],
                    'research_progress':self.research_progress(tid if self.config['condition'] in ('S','I') else None),
                    'followup_candidate_id':entry.get('plan_followup_candidate_id')}
            prompt = (self.root / 'inputs/executor_role.md').read_text() + '\n' + json.dumps(context, ensure_ascii=False)
            fixture = self.config.get('simulation', {}).get('tasks', {}).get(tid)
            if isinstance(fixture, list):
                fixture = fixture[entry.get('native_invocations', 0)]
            entry.pop('resume_pending', None)
            self.start(tid, 'executor', work, prompt, work / 'RETURN.json', entry, fixture)

    def research_deadline(self):
        reserve = max(self.config.get('delivery_reserve_seconds', 0),
                      self.config.get('closeout', {}).get('seconds', 0) if self.config.get('condition') == 'D' else 0)
        return self.config['budget']['deadline_epoch'] - reserve

    def research_progress(self,tid=None):
        """Verified score arithmetic and current original-budget fractions."""
        path=self.root/'inputs/STARTPOINT.json';manifest=read_json(path) if path.exists() else {}
        settings=self.config.get('evaluation',manifest.get('evaluation',{}));metric=settings.get('metric')
        mode=settings.get('mode',self.config['task']['metrics'].get('direction','max'));sign=1 if mode=='max' else -1
        records=[r for r in self.state.get('candidates',[]) if tid is None or r['task_id']==tid]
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
        limits=self.config['budget'];requests=self.budget.data['requests']
        if tid is not None and self.config['condition']=='I':
            request_limit=self.state['tasks'][tid]['task']['budget'].get('model_requests')
            used=sum(r['owner']==tid for r in requests);scope='own_independent_allocation'
        else:request_limit=limits.get('model_requests');used=self.budget.data['model_requests'];scope='whole_condition'
        declared=[t['budget']['seconds'] for t in self.config.get('independent_tasks',[])]
        total_seconds=limits.get('time_limit_seconds') or max(declared or [limits['deadline_epoch']-self.config['started_epoch']])
        seconds=max(0,self.research_deadline()-time.time());left=max(0,request_limit-used) if request_limit is not None else None
        return {'measured_gain_from_startpoint':sign*(best[0]-start) if best and start is not None else None,
            'best_saved_value':best[0] if best else None,'host_receipt':best[1] if best else None,
            'gap_to_known_best':sign*(known['value']-best[0]) if best and known else None,
            'known_best_reference':known,
            'comparison_note':'Gap is descriptive when a platform/page score and local estimator use different protocols; it is not a controlled performance estimate.',
            'remaining_research_seconds':seconds,'remaining_time_fraction':min(1,seconds/total_seconds) if total_seconds>0 else None,
            'remaining_model_requests':left,'remaining_request_fraction':left/request_limit if request_limit is not None else None,
            'request_limit_enforced':request_limit is not None,'request_scope':scope}

    def compact_return(self, value):
        if not value:return None
        evaluation=value.get('evaluation') or {}
        results=evaluation.get('results') or {}
        config=evaluation.get('config') or {}
        delivery=value.get('delivery_validation') or {}
        return {'status':value.get('status'),'reason':str(value.get('reason',''))[:400],
            'conclusion':str(value.get('conclusion',''))[:900],
            'native_interruption':value.get('native_interruption'),
            'candidate':value.get('candidate'),'host_evaluation':value.get('host_evaluation'),
            'evaluation':{'config':{k:config[k] for k in ('metric','mode','receipt') if k in config},
                'results':{k:v for k,v in results.items() if v is None or type(v) in (int,float,bool) or isinstance(v,str) and len(v)<160}},
            'delivery_validation':{'valid':delivery.get('valid'),'reason':str(delivery.get('reason',''))[:300]},
            'next_plan':str(value.get('next_plan',''))[:600],
            'summary_scope':'Prompt projection only; full return remains in live state and original task records.'}

    def start_director(self):
        number = self.state['director_invocations']
        self.state['director_invocations'] += 1
        owner = 'director-' + str(number)
        work = self.root / 'director' / owner
        work.mkdir(parents=True, exist_ok=True)
        feedback = {tid: self.task_feedback(tid, e)
                    for tid, e in self.state['tasks'].items()}
        for view in feedback.values():
            view['task']={k:v for k,v in view['task'].items() if k in ('id','line_id','question','hypothesis','startpoint','budget','executor_tier','family','deanchor','inspiration_ids')}
            for key in ('question','hypothesis'):
                if key in view['task']:view['task'][key]=str(view['task'][key])[:400]
            for key in ('return','previous_return'):view[key]=self.compact_return(view[key])
        decisions={key:{'id':key,'action':d['action'],'based_on_revision':d['based_on_revision'],
            'reason':d['reason'][:320],'task_ids':d.get('task_ids',[t['id'] for t in d.get('tasks',[])])}
            for key,d in self.state['decisions'].items()}
        context = {'task': self.config['task'], 'inputs': read_json(self.root / 'inputs/manifest.json'),
                   'feedback': feedback, 'remaining_budget': self.budget_context(),
                   'frozen_method_entries': self.method_entries(), 'revision': self.state['revision'],
                   'phase': self.state['phase'], 'closeout': self.config.get('closeout', {}),
                   'live_state_path': str(self.root / 'live/STATE.json'),
                   'live_budget_path': str(self.root / 'live/COST.json'),
                   'previous_decisions': decisions, 'last_rejection': (
                       self.state.get('last_rejection') if self.state.get('last_rejection',{}).get('revision') == self.state['revision']
                       and self.state.get('last_rejection',{}).get('phase') == self.state['phase'] else None),
                   'deadline_epoch': self.config['budget']['deadline_epoch'],
                   'max_executors': self.config['max_executors'], 'decision_path': str(work / 'DECISION.json')}
        context['direction_pool']=self.state.get('direction_pool',[])
        context['feedback_detail_location']={'file':str(self.root/'live/STATE.json'),
            'task_key':'tasks[task_id]','decisions_key':'decisions[decision_id]',
            'usage':'Read one selected record, not the entire state file.'}
        child_counts = self._archive_children_counts()
        context['candidate_pool']=[]
        for r in self.state.get('candidates',[]):
            t_entry = self.state['tasks'].get(r['task_id'])
            ws = (t_entry['workspace'] if t_entry and t_entry.get('status') in TERMINAL
                  and Path(t_entry['workspace']).exists() else None)
            context['candidate_pool'].append({
                'id':r.get('id'),'task_id':r['task_id'],
                'parent_id':r.get('code_parent_candidate_id'),
                'family':r.get('family'),
                'children_count':child_counts.get(r.get('id'), 0),
                'deanchored':bool(r.get('deanchored', False)),
                'inspiration_ids':list(r.get('inspiration_ids') or []),
                'workspace':ws,
                **self.compact_return(r['return']),
            })
        if self.config.get('executor_tiers'):
            context['executor_tiers']={k:v['name'] for k,v in self.config['executor_tiers'].items()}
        anchor_targets = [
            item.get('target') or item.get('source')
            for item in self.config.get('native', {}).get('readonly_paths', [])
            if isinstance(item, dict) and item.get('anchor')
        ]
        if anchor_targets:
            context['deanchor_anchor_targets'] = anchor_targets
        context['research_capacity']=self.state.get('research_capacity',{})
        context['idle_control_turn_seconds']=self.config.get('director_idle_turn_seconds',180)
        if self.config.get('solution_api'):
            context['task_inference_api']={'virtual_base':'http://model.rsi/task-api',
                'guide':self.config['solution_api'].get('guide'),'cost':str(self.root/'live/EXPERIMENT_API_COST.json'),
                'purpose':'Available to Executors for task data/model inference; estimates and actual costs separate from research control calls.'}
        context['previous_checkpoint']={'selection':self.state.get('saved_selection'),
            'research_progress':self.research_progress()}
        if self._mid_enabled():
            context['mid_submissions'] = self._mid_feedback_summary()
        zoo_index_p = self.root / 'inputs/zoo/INDEX.json'
        if zoo_index_p.is_file():
            try:
                z_idx = read_json(zoo_index_p)
                zoo_root = (self.root / 'inputs/zoo').resolve()
                context['model_zoo'] = {
                    'index_md': str(zoo_root / 'INDEX.md'),
                    'metric': z_idx.get('metric'),
                    'mode': z_idx.get('mode'),
                    'families': [
                        {
                            'family': f.get('family'),
                            'value': f.get('value'),
                            'deanchored': f.get('deanchored'),
                            'candidate_id': f.get('candidate_id'),
                            'source_run': f.get('source_run'),
                            'candidate_path': str(zoo_root / f['candidate_rel']) if f.get('candidate_rel') else None,
                            'delivery_path': str(zoo_root / f['delivery_rel']) if f.get('delivery_rel') else None,
                            'resumable_startpoint': str(zoo_root / f['workspace_rel']) if f.get('workspace_rel') else None,
                        }
                        for f in z_idx.get('families', [])
                    ],
                }
            except (OSError, ValueError, TypeError):
                pass
        prompt = (self.root / 'inputs/director_role.md').read_text() + '\n' + json.dumps(context, ensure_ascii=False)
        entry = {'session': str(uuid.uuid4()), 'deadline_epoch': self.config['budget']['deadline_epoch'],
                 'feedback_revision': self.state['revision'], 'phase': self.state['phase'], 'started_epoch': time.time()}
        self.state['director'] = entry
        self.state['last_director_revision'] = self.state['revision']
        fixture = None
        if self.config['backend'] == 'simulation':
            fixture = self.config['simulation']['decisions'][str(self.state['revision'])]
        self.start(owner, 'director', work, prompt, work / 'DECISION.json', entry, fixture)

    def queue_director_transport(self, entry):
        session = native_session(entry['evidence'])
        if (not session or self.budget.exhausted() or entry['owner'] in self.budget.denied_owners
                or time.time() >= entry['deadline_epoch']):
            return False
        entry.update(status='pending', session=session, resume=True)
        defer_transport_retry(entry)
        self.save()
        self.event('director.transport_retry', {'owner': entry['owner'], 'evidence': entry['evidence'],
                   'retry_at': entry['transport_retry_at'], 'deadline_epoch': entry['deadline_epoch']})
        return True

    def resume_director(self, entry, interruption):
        old = read_json(Path(entry['evidence']) / 'SPEC.json')
        instruction = {
            'provider_transport': '核对原会话的决定、产物及当前反馈后继续，沿用原截止与预算。',
            'structured_output_missing': '上次回传为空。核对已有决定，写入当前 revision 的完整 DECISION.json，再用简短 JSON 回传。沿用原截止和预算。',
        }.get(interruption, '核对已有决定和产物后继续，长输出拆段保存。原输出上限、截止和总预算不变。')
        entry.pop('transport_retry_at', None)
        if interruption != 'provider_transport':
            entry.pop('transport_retry_delay', None)
        prompt = json.dumps({'native_interruption': interruption, 'continuation_instruction': instruction,
                             'remaining_budget': self.budget_context(), 'revision': self.state['revision']},
                            ensure_ascii=False)
        self.start(entry['owner'], 'director', old['workspace'], prompt, entry['output'], entry)

    def director_review_due(self, entry):
        if (self.config['backend'] != 'native' or self.state['phase'] != 'research' or
                any(e['status'] in ('pending','running','evaluating') for e in self.state['tasks'].values())):
            entry.pop('idle_since_epoch',None)
            return False
        now=time.time()
        entry.setdefault('idle_since_epoch',now)
        return now-entry['idle_since_epoch'] >= self.config.get('director_idle_turn_seconds',180)

    def review_idle_director(self, entry):
        """Bound an idle control turn, retaining its decision or native session."""
        owner=entry['owner'];evidence=Path(entry['evidence'])
        old=read_json(evidence/'SPEC.json')
        process=self.processes.get(owner)
        stop_owned(entry,process)
        if process:process.wait(timeout=3)
        self.event('director.idle_review',{'owner':owner,'evidence':str(evidence),
            'revision':self.state['revision'],'deadline_epoch':self.config['budget']['deadline_epoch']})
        output=Path(entry['output'])
        if output.is_file():
            try:
                decision=read_json(output)
                entry['status']='completed'
                self.apply_decision(decision)
                return
            except (OSError,ValueError,KeyError,TypeError) as error:
                self.event('director.idle_decision_rejected',{'owner':owner,'reason':str(error)})
        session=native_session(evidence)
        if session:entry.update(session=session,resume=True)
        entry['idle_since_epoch']=time.time()
        prompt=('' if session else old['prompt']+'\n')+json.dumps({'control_turn_review':
            '执行槽空闲。先提交可执行DECISION，或给出有依据的等待理由；需要较长调查时可派Executor。'
            '运行中目录未挂载给Director不表示任务消失；previous_return是前一轮结果，当前状态看execution的宿主事实。',
            'revision':self.state['revision'],'live_state_path':str(self.root/'live/STATE.json'),
            'remaining_budget':self.budget_context()},ensure_ascii=False)
        self.start(owner,'director',old['workspace'],prompt,entry['output'],entry)

    def budget_context(self):
        limits = self.config['budget']
        reserve = self.config.get('closeout', {})
        research_deadline = self.research_deadline()
        def remaining(key, reserve_amount=0):
            return max(0, limits[key] - reserve_amount - self.budget.data[key]) if limits.get(key) is not None else None
        total=limits.get('gpu_seconds',0)
        ledger=self.root/'control/GPU_BUDGET.json'
        jobs=list(read_json(ledger).get('jobs',{}).values()) if ledger.exists() else []
        charged=sum(j.get('charged_seconds',0) for j in jobs)
        reserved=sum(j.get('reserved_seconds',0) for j in jobs)
        return {'limits': limits, 'spent': {k: self.budget.data[k] for k in
            ('model_requests', 'request_bytes', 'input_tokens', 'output_tokens', 'cost_usd')},
            'remaining': {'model_requests': remaining('model_requests'),
                          'request_bytes': remaining('request_bytes'),
                          'seconds': max(0, limits['deadline_epoch'] - time.time())},
            'api_dollars':self.budget.api_dollars(),
            'gpu_job_wall':{'limit_seconds':total,'charged_seconds':charged,'reserved_seconds':reserved,
                'group_remaining_seconds':max(0,total-charged-reserved),
                'director_direct_job_limit_seconds':0,
                'scope':'Shared group GPU job wall time; Director may dispatch Executor allocations even though its direct-job limit is zero'},
            'phase': self.state['phase'], 'closeout': self.config.get('closeout', {}),
            'research_remaining': {
                'model_requests': remaining('model_requests',reserve.get('model_requests',0)) if self.state['phase'] == 'research' else 0,
                'seconds': max(0, research_deadline - time.time()) if self.state['phase'] == 'research' else 0},
            'research_deadline_epoch': research_deadline,
            'source': str(self.root / 'live/COST.json')}

    def collect_return(self, tid, entry, reason=None):
        path = Path(entry['output'])
        checkpoint = Path(entry['workspace'])/'CANDIDATE_CHECKPOINT.json'
        checkpoint_owned = False
        if checkpoint.is_file():
            try:
                ckpt_doc = read_json(checkpoint)
                checkpoint_owned = isinstance(ckpt_doc, dict) and ckpt_doc.get('task_id') == tid
            except (OSError, ValueError, TypeError):
                checkpoint_owned = False
        alive = self.state['status']=='running' and time.time()<self.config['budget']['deadline_epoch']
        can_recover = bool(self.config.get('evaluation')) and checkpoint_owned and alive
        interruption = native_recovery_reason(entry['evidence'])
        recovered = False
        recovered_source = checkpoint
        output_length_return_recovered = False
        exit_record = {}
        try:
            exit_path = Path(entry['evidence'])/'EXIT.json'
            exit_record = read_json(exit_path) if exit_path.exists() else {}
            script_return = None
            if (exit_record.get('exit_code') != 0 and reason is None and interruption == 'output_length'
                    and alive and path.is_file()):
                try:
                    doc = read_json(path)
                    if isinstance(doc, dict) and RETURN_FIELDS <= doc.keys() and doc.get('task_id') == tid:
                        script_return = doc
                except (OSError, ValueError, TypeError):
                    script_return = None
            if script_return is not None and script_return.get('candidate') is None:
                output_length_return_recovered = True
            elif script_return is not None and script_return.get('candidate') and bool(self.config.get('evaluation')) and not can_recover:
                recovered = True
                recovered_source = path
            elif can_recover and (reason is not None or exit_record.get('exit_code') != 0):
                path = checkpoint; recovered = True; recovered_source = checkpoint
            elif exit_record.get('exit_code') != 0:
                raise ValueError('Native execution failed; preserve any partial artifact')
            try:
                result = read_json(path)
                if not isinstance(result,dict) or not RETURN_FIELDS <= result.keys():
                    raise ValueError('Incomplete RETURN contract')
            except (OSError,ValueError,TypeError):
                if not can_recover or recovered:
                    raise
                path = checkpoint; result = read_json(path); recovered = True; recovered_source = checkpoint
            archive = Path(entry['evidence']) / 'RETURN.raw.json'
            if not archive.exists():
                original = Path(entry['output'])
                shutil.copyfile(original if original.is_file() else path, archive)
            if recovered and recovered_source == checkpoint:
                shutil.copyfile(checkpoint, Path(entry['evidence'])/'CANDIDATE_CHECKPOINT.raw.json')
            if not RETURN_FIELDS <= result.keys() or result['schema_version'] != 1:
                raise ValueError('Incomplete RETURN contract')
            if result['task_id'] != tid or result['status'] not in TERMINAL - {'stopped'}:
                raise ValueError('Return identity/status differs')
            if not {'config', 'results'} <= result['evaluation'].keys():
                raise ValueError('Return needs explicit evaluation configuration and result')
            if any(not isinstance(result[k], list) for k in ('negative_findings', 'artifacts', 'raw_records')):
                raise ValueError('Return evidence references must be arrays')
            candidate = result['candidate']
            if candidate:
                if result['status'] == 'completed' and not self.config.get('evaluation') and any(not isinstance(result['evaluation'][k], dict) or
                        not result['evaluation'][k] for k in ('config', 'results')):
                    raise ValueError('Completed candidate has no recorded evaluation configuration/results')
                workspace_dir = Path(entry['workspace']).resolve()
                value = Path(candidate['path'])
                value = value if value.is_absolute() else workspace_dir / value
                value = value.resolve()
                owned_frozen = next((r for r in reversed(self.state.get('candidates', []))
                    if r.get('task_id') == tid and isinstance((r.get('return') or {}).get('candidate'), dict)
                    and Path(r['return']['candidate']['path']).resolve() == value), None)
                if (not value.is_relative_to(workspace_dir) and owned_frozen is None) or not value.is_file():
                    raise ValueError('Candidate is not an artifact in the owned workspace')
                candidate['path'] = str(value)
                if candidate.get('delivery_path'):
                    delivery = Path(candidate['delivery_path'])
                    delivery = (delivery if delivery.is_absolute() else workspace_dir / delivery).resolve()
                    frozen_delivery = (Path(owned_frozen['return']['candidate']['delivery_path']).resolve()
                        if owned_frozen and owned_frozen['return']['candidate'].get('delivery_path') else None)
                    if not delivery.is_relative_to(workspace_dir) and delivery != frozen_delivery:
                        result['delivery_input_error']='Delivery path is outside the owned workspace'
                        candidate.pop('delivery_path')
                    elif delivery.exists() and not (delivery.is_file() or delivery.is_dir()):
                        result['delivery_input_error']='Delivery must be a file or directory'
                        candidate.pop('delivery_path')
                    else:
                        # Format/missing-content failures belong to the separate
                        # Host qualification, not to development-return parsing.
                        candidate['delivery_path'] = str(delivery)
            if result.get('action', 'finish') not in ('checkpoint', 'finish'):
                raise ValueError('Return action must be checkpoint or finish')
            if output_length_return_recovered:
                result['output_length_return_recovery'] = {
                    'source': str(path), 'native_exit_code': exit_record.get('exit_code')}
            if recovered:
                if result['status']!='completed' or not candidate:
                    raise ValueError('Saved checkpoint must name an existing candidate awaiting Host validation')
                result.update(action='checkpoint', checkpoint_recovery={
                    'source':str(recovered_source),'native_exit_code':exit_record.get('exit_code'),
                    'host_stop_reason':reason,'scope':'Explicit saved files; not a successful native exit or a qualified delivery'})
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            recovered = False
            result = failure(tid, reason or f'Execution/return failure ({type(error).__name__}): {error}; raw output is preserved',
                             'budget_exhausted' if reason == 'allocation_deadline' else 'failed')
        # Recovery is a Host observation, including when a researcher reused an old RETURN.
        result.pop('native_interruption', None)
        if reason and not recovered:
            result = {**result, 'status': 'budget_exhausted' if reason in ('allocation_deadline', 'model_allocation_exhausted', 'original_deadline', 'research_window_closed') else 'failed', 'reason': reason}
        result['native_exit_code'] = exit_record.get('exit_code')
        if reason:
            result['host_stop_reason'] = reason
        denial=self.budget.denied_reasons.get(tid)
        if denial:
            result['budget_denial']={'owner':tid,'reason':denial,
                'owner_api_usd_limit':entry['task']['budget'].get('api_usd_limit'),
                'group_api_dollars':self.budget.api_dollars()}
            result['reason']+='; Host admission: '+denial
        result['backend'] = self.config['backend']
        result['native_records'] = entry['evidence']
        if reason is None and result['status'] == 'failed' and not denial:
            if interruption:
                result['reason'] = ('Native ' + interruption + ' interrupted before a completed RETURN; '
                                    'original error and partial artifacts remain in ' + entry['evidence'])
                if native_retry_session(entry, interruption):
                    result['native_interruption'] = interruption
            elif exit_record.get('failure') == 'CLAUDE_MAX_TURNS':
                result['reason'] = 'Claude reached the configured invocation turn limit; raw output is preserved'
        if result['status'] == 'completed' and result.get('candidate') and self.config.get('evaluation'):
            self.start_evaluation(tid, entry, result)
            return
        self.finish_return(tid, entry, result)

    def start_evaluation(self, tid, entry, result):
        folder = self.root / 'evaluations' / (tid + '-' + str(entry.get('native_invocations', 0)))
        folder.mkdir(parents=True, exist_ok=True)
        settings = copy.deepcopy(self.config['evaluation'])
        settings.setdefault('known_results', [])
        for record in self.state['candidates']:
            prior = record['return'].get('host_evaluation')
            if prior:
                receipt = read_json(prior)
                settings['known_results'].append({'candidate': receipt['candidate'], 'receipt': prior})
        whole_deadline = self.config['budget']['deadline_epoch']
        if self.config['condition'] in ('S', 'I'):
            eval_deadline = whole_deadline
        else:
            reserve_seconds = max(0, self.config.get('closeout', {}).get('seconds', 0))
            eval_deadline = min(whole_deadline, max(entry['deadline_epoch'], whole_deadline - reserve_seconds // 2))
        request = {'candidate': result['candidate']['path'], 'evaluation': settings,
            'workspace': entry['workspace'], 'evidence': str(folder),
            'deadline_epoch': eval_deadline}
        if self.config.get('delivery_validation'):
            delivery_settings=copy.deepcopy(self.config['delivery_validation'])
            delivery_settings.setdefault('known_results',[])
            for record in self.state['candidates']:
                prior=record['return'].get('delivery_validation',{})
                if prior.get('valid'):
                    delivery_settings['known_results'].append({'candidate':prior['candidate'],'receipt':prior['receipt']})
            request.update(delivery_candidate=result['candidate'].get('delivery_path'),
                           delivery_validation=delivery_settings,
                           delivery_input_error=result.get('delivery_input_error'))
        write_json(folder / 'REQUEST.json', request)
        source = Path(self.config['native']['host_source'])
        python = self.config['native'].get('host_python', sys.executable)
        command = [python, '-B', str(source / 'rsi-host'), 'evaluate-candidate', '--request', str(folder / 'REQUEST.json')]
        with (folder / 'helper.log').open('a') as log:
            process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
        key = tid + ':evaluation'
        self.processes[key] = process
        entry.update(status='evaluating', pending_return=result,
            evaluation={'pid': process.pid, 'process_identity': process_identity(process.pid),
                'backend': 'native', 'host_source': str(source), 'folder': str(folder),
                'owner': key, 'deadline_epoch': eval_deadline})
        self.save()

    def collect_evaluation(self, tid, entry):
        operation = entry['evaluation']
        result = entry.pop('pending_return')
        try:
            receipt_path = Path(operation['folder']) / 'RECEIPT.json'
            receipt = read_json(receipt_path)
            if receipt.get('valid') is not True:
                raise ValueError('Host rejected the candidate')
            result['researcher_evaluation'] = result['evaluation']
            result['evaluation'] = {'config': {'metric': receipt['metric'], 'mode': receipt['mode'],
                'protocol': receipt['protocol'], 'receipt': str(receipt_path)},
                'results': {**receipt['results'], receipt['metric']: receipt['value']}}
            result['candidate'] = {**result['candidate'], 'original_path': result['candidate']['path'],
                                   'path': receipt['candidate']}
            result['host_evaluation'] = str(receipt_path)
            if self.config.get('delivery_validation'):
                result['delivery_validation']=receipt.get('delivery',{'valid':False,'reason':'No Host delivery qualification'})
                result['candidate'].pop('delivery_path',None)
                if result['delivery_validation'].get('valid'):
                    result['candidate']['delivery_path']=result['delivery_validation']['candidate']
        except (OSError, ValueError, KeyError, TypeError) as error:
            result = failure(tid, 'Host candidate evaluation failed: ' + str(error))
            scorer_result = Path(operation['folder'])/'SCORER_RESULT.json'
            if scorer_result.exists():
                result['host_feedback'] = read_json(scorer_result)
            error_path = Path(operation['folder']) / 'ERROR.json'
            if error_path.exists():
                result['reason'] = 'Host candidate evaluation failed: ' + read_json(error_path)['reason']
            result['host_evaluation_error'] = str(error_path)
        self.finish_return(tid, entry, result)

    def finish_return(self, tid, entry, result):
        followup_id=entry.get('plan_followup_candidate_id')
        context=Path(entry.get('evidence') or self.root/'native'/tid)/'RESOURCE_CONTEXT.json'
        if context.is_file():
            facts=read_json(context)
            result['host_resource_facts']={'snapshot':str(context),
                'index':str(context.with_suffix('.md')),'checked_epoch':facts['checked_epoch'],
                'observation_scope':'native_turn_start; refresh in the next native turn',
                'task_limits':facts['status']['task_limits'],
                'gpu_job_wall_remaining_seconds':facts['status']['gpu_job_wall_remaining_seconds'],
                'assets':[{'id':a['id'],'complete_on_disk':a.get('complete_on_disk'),
                           'execution_access':a.get('execution_access',{})} for a in facts['assets']]}
        continuation = (result.get('action') == 'checkpoint' or result.get('host_evaluation_error') or result.get('native_interruption') or
            (self.config['condition'] in ('S','I') and self.config.get('research_stop_policy') == 'fixed-deadline'))
        if result.get('status') == 'completed' and result.get('candidate'):
            if self.config.get('delivery_validation') and result['candidate'].get('delivery_path'):
                result['candidate']=freeze_candidate(result['candidate'],self.root/'candidates'/
                    (tid+'-'+str(entry.get('native_invocations',0))),run_root=self.root)
            elif continuation and not result.get('host_evaluation'):
                original = Path(result['candidate']['path'])
                saved = self.root / 'candidates' / (tid + '-' + str(entry.get('native_invocations', 0))) / original.name
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, saved)
                saved.chmod(0o400)
                result['candidate'] = {**result['candidate'], 'path': str(saved), 'original_path': str(original)}
            candidate_id=tid+':'+str(entry.get('native_invocations',0))
            family = result.get('family') if isinstance(result.get('family'), str) and result.get('family') else (entry.get('family') or entry['task'].get('line_id') or tid)
            self.state['candidates'].append({'id':candidate_id,'task_id':tid,'return':copy.deepcopy(result),
                'next_plan':result.get('next_plan'),
                'plan_status':'recorded' if result.get('next_plan') else 'not_recorded',
                'code_parent_candidate_id':entry.get('inherited_candidate_id'),
                'family':family,'deanchored':bool(entry.get('deanchor',False)),
                'inspiration_ids':list(entry.get('inspiration_ids') or []),
                'followups':[]})
            entry['plan_followup_candidate_id']=candidate_id
        if (self.config['backend'] == 'native' and result.get('status') == 'completed'
                and result.get('shared_artifacts') and (shared_root := self.shared_cache_root()) is not None):
            try:
                evidence_dir = Path(entry.get('evidence') or self.root / 'native' / tid) / 'publish-shared'
                evidence_dir.mkdir(parents=True, exist_ok=True)
                req_path = evidence_dir / 'PUBLISH_SHARED.json'
                write_json(req_path, {
                    'workspace': entry['workspace'],
                    'shared_root': str(shared_root),
                    'task_id': tid,
                    'items': result['shared_artifacts'],
                    'evidence': str(evidence_dir),
                })
                proc = subprocess.run(
                    host_cli_command(self.config['native']['host_source'], 'publish-shared',
                                     '--request', str(req_path), host_python=_host_python(self.config)),
                    capture_output=True, text=True, check=False,
                )
                if proc.returncode == 0:
                    result['published_shared_artifacts'] = json.loads(proc.stdout)
                else:
                    err_file = evidence_dir / 'ERROR.json'
                    detail = (read_json(err_file).get('reason') if err_file.is_file()
                              else (proc.stderr or proc.stdout).strip())
                    result['shared_artifact_error'] = detail or f'publish-shared exit {proc.returncode}'
            except (OSError, ValueError, TypeError) as error:
                result['shared_artifact_error'] = str(error)
        write_json(self.root / 'tasks' / tid / 'RETURN.json', result)
        entry.update(status=result['status'], **{'return': result})
        requeue = ((result['status'] == 'completed' or result.get('host_evaluation_error') or result.get('native_interruption')) and continuation and
                self.state['status'] == 'running' and not entry.get('stop_requested') and
                (self.state['phase'] == 'research' or (entry.get('delivery_only') and result.get('native_interruption'))) and time.time() < entry['deadline_epoch'] and
                tid not in self.budget.denied_owners and not self.budget.exhausted())
        actual_session = native_session(entry['evidence']) if requeue else None
        if requeue and result.get('native_interruption') == 'provider_transport':
            requeue = bool(actual_session) and defer_transport_retry(entry)
        if requeue:
            if actual_session:
                entry['session'] = actual_session
                entry['resume'] = True
            output = Path(entry['output'])
            if output.exists():
                archive = Path(entry['evidence']) / 'RETURN.raw.json'
                if not archive.exists():
                    shutil.copyfile(output, archive)
                output.unlink()
            entry.update(status='pending', resume_pending=True)
        else:
            entry.pop('resume_pending', None)
        retry_only = transport_retry_only(result, bool(requeue))
        if not retry_only:
            entry.pop('transport_retry_delay', None)
            entry.pop('transport_retry_at', None)
        feedback_changed = not (retry_only and self.config['condition'] == 'D' and self.state['phase'] == 'research')
        if followup_id and feedback_changed:
            previous=next((r for r in self.state['candidates'] if r.get('id')==followup_id),None)
            if previous:
                observed={'candidate_id':followup_id,'task_id':tid,'native_invocation':entry.get('native_invocations',0),
                    'planned_next':previous.get('next_plan'),'researcher_reported_outcome':result.get('plan_outcome'),
                    'actual_return_status':result['status'],'reason':result.get('reason'),
                    'host_evaluation':result.get('host_evaluation'),'raw_records':result.get('raw_records',[]),
                    'native_records':entry.get('evidence'),
                    'measured_progress':self.research_progress(tid if self.config['condition'] in ('S','I') else None)}
                previous.setdefault('followups',[]).append(observed)
                self.event('candidate.followup',observed)
        if entry['status'] in TERMINAL:
            cleanup=self.close_gpu_jobs('GPU_LINE-'+tid+'-'+str(entry.get('native_invocations',0))+'.json',
                                        workspaces=[entry['workspace']])
            if cleanup is not None:
                entry['gpu_cleanup']=cleanup
                result['resource_cleanup']=cleanup
                write_json(self.root/'tasks'/tid/'RETURN.json',result)
        tags=outcome_tags(result,controller_reason=self.state.get('reason'),
                          delivery_required=bool(self.config.get('delivery_validation')))
        result.update(tags)
        for record in self.state.get('candidates',[]):
            if record['task_id']==tid and record.get('id')==tid+':'+str(entry.get('native_invocations',0)):
                record['return'].update(tags)
        write_json(self.root/'tasks'/tid/'RETURN.json',result)
        if feedback_changed:
            self.state['revision'] += 1
        self.save()
        self.event('return', {'task_id': tid, 'return': result, 'feedback_changed': feedback_changed,
                              'transport_retry_at': entry.get('transport_retry_at')})

    def choose(self, tid, path, final=True):
        resolved_path = str(Path(path).resolve())
        saved = self.state.get('saved_selection')
        if isinstance(saved, dict) and saved.get('path') and resolved_path == str(Path(saved['path']).resolve()):
            saved_tid = saved['task_id']
            if tid == saved_tid or (isinstance(tid, str) and (tid.startswith(saved_tid + ':') or tid.startswith(saved_tid + '-'))):
                tid = saved_tid
                path = saved['source']
                resolved_path = str(Path(path).resolve())
        matches = []
        for record in self.state['candidates']:
            cand = (record.get('return') or {}).get('candidate') or {}
            cand_paths = {str(Path(p).resolve()) for p in (cand.get('path'), cand.get('delivery_path'), cand.get('original_path')) if p}
            rec_id = record.get('id', '')
            archive_slug = rec_id.replace(':', '-') if ':' in rec_id else rec_id
            if resolved_path in cand_paths and tid in (record['task_id'], rec_id, archive_slug):
                matches.append((record['task_id'], record['return']))
        if matches:
            tid, result = matches[-1]
            path = result['candidate']['path']
            resolved_path = str(Path(path).resolve())
        else:
            entry = self.state['tasks'].get(tid, {})
            result = entry.get('return', {})
        candidate = result.get('candidate')
        if result.get('status') != 'completed' or not candidate or resolved_path != str(Path(candidate['path']).resolve()):
            available = [f"{r['task_id']} ({r['return']['candidate']['path']})"
                         for r in self.state.get('candidates', [])
                         if r.get('return', {}).get('status') == 'completed' and (r['return'].get('candidate') or {}).get('path')]
            hint = '; available candidates: ' + ', '.join(available[:8]) if available else ''
            raise ValueError('Final selection must identify a completed, returned candidate' + hint)
        delivery = result.get('delivery_validation', {})
        if self.config.get('delivery_validation') and delivery.get('valid') is not True:
            raise ValueError('Candidate has a development score but no qualified delivery: ' + delivery.get('reason', 'incomplete delivery'))
        if not final:
            if (saved and saved.get('task_id') == tid and saved.get('source') == str(path)):
                return
            target = self.root / 'checkpoints' / str(self.state['revision']) / Path(path).name
            freeze_file(path, target, run_root=self.root)
            self.state['saved_selection'] = {'task_id': tid, 'path': str(target), 'source': str(path),
                'evaluation': result['evaluation'], 'saved_epoch': time.time()}
            if self.config.get('delivery_validation'):
                self.state['saved_selection'].update(delivery_source=candidate['delivery_path'], delivery_validation=delivery)
            self.state['revision'] += 1
            self.save()
            return
        selected_path = candidate['delivery_path'] if self.config.get('delivery_validation') else path
        if self.state.get('selection'):
            if self.state['selection']['task_id'] != tid or self.state['selection']['source'] != str(path):
                raise ValueError('Final candidate is already locked')
            self.finish('completed')
            return
        # Freeze selected bytes before any final evaluator may read them.
        target = self.root / 'selected' / Path(selected_path).name
        freeze_file(selected_path, target, run_root=self.root)
        self.state['selection'] = {'task_id': tid, 'path': str(target), 'source': str(path),
                                   'locked_epoch': time.time(), 'evaluation': result['evaluation']}
        if self.config.get('delivery_validation'):
            self.state['selection'].update(delivery_source=selected_path, delivery_validation=delivery)
        self.finish('completed')

    def promote_saved_selection(self):
        if (self.state.get('selection') or self.stop_requested or
                (self.root / 'STOP').exists() or self.state['status'] != 'running'):
            return False
        saved = self.state.get('saved_selection')
        if saved:
            try:
                self.choose(saved['task_id'], saved['source'], final=True)
                return True
            except (OSError, ValueError, KeyError, TypeError):
                if self.state.get('selection'):
                    raise
        # Closeout can arrive before the Director checkpoints a selection.
        # Keep its explicit choice first, then reuse the existing Host-qualified
        # queue (including T0); never let an unqualified score become delivery.
        if self.config.get('evaluation') and self.config.get('delivery_validation'):
            return self.choose_best()
        return False

    def choose_best(self):
        candidates = [(row['task_id'], row['return']) for row in self.state['candidates']]
        if not candidates:
            candidates = [(tid, e['return']) for tid, e in self.state['tasks'].items()
                if e.get('return', {}).get('status') == 'completed' and e['return'].get('candidate')]
        rule = self.config.get('selection') or {
            'metric': (self.config.get('evaluation') or {}).get('metric', self.config['task']['metrics'].get('primary', 'dev_score')),
            'mode': self.config['task']['metrics'].get('direction', 'max')}
        if self.config.get('evaluation') or self.config.get('selection') or self.config['condition'] == 'I':
            scored = [(tid, result, result['evaluation']['results'].get(rule['metric']))
                      for tid, result in candidates if isinstance(result['evaluation']['results'], dict)]
            incomplete=[{'task_id':tid,'reason':result.get('delivery_validation',{}).get('reason','incomplete delivery')}
                        for tid,result,_ in scored if self.config.get('delivery_validation') and
                        result.get('delivery_validation',{}).get('valid') is not True]
            eligible = [row for row in scored if type(row[2]) in (int, float) and math.isfinite(row[2]) and
                        (not self.config.get('delivery_validation') or row[1].get('delivery_validation',{}).get('valid') is True)]
            eligible.sort(key=lambda row: ((-row[2] if rule['mode'] == 'max' else row[2]), row[0]))
            self.state['selection_audit'] = {'metric': rule['metric'],
                'eligible': [row[0] for row in eligible],
                'incomplete_deliveries':incomplete,
                'unscored': [tid for tid, _, value in scored if type(value) not in (int, float) or not math.isfinite(value)]}
            candidates = [(tid, result) for tid, result, _ in eligible]
        queue = candidates[:3]
        starting = {r['task_id'] for r in self.state.get('candidates',[])
                    if r.get('source') == 'host_qualified_startpoint'}
        baseline = next((row for row in candidates if row[0] in starting), None)
        if baseline and baseline not in queue:
            queue.append(baseline)
        audit = self.state.setdefault('selection_audit',{})
        audit.update(attempted=[],fallback_rejections=[])
        for tid, result in queue:
            audit['attempted'].append(tid)
            try:
                self.choose(tid, result['candidate']['path'])
                return True
            except (OSError,ValueError) as error:
                # Final/private evaluation is never a reason to try another
                # candidate. Only pre-lock delivery failures may fall through.
                if self.state.get('selection'):
                    raise
                audit['fallback_rejections'].append({'task_id':tid,'reason':str(error)})
                self.event('selection.delivery_unavailable',audit['fallback_rejections'][-1])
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
            if action=='dispatch' and not self.state.get('direction_pool'):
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
        if decision.get('mid_submit') is not None and self.state['phase'] == 'closeout':
            raise ValueError('Closeout phase forbids staging new MID submissions')
        admission_revision = self.state['revision']
        admission_budget = self.budget_context()
        if action == 'dispatch':
            for task in decision['tasks']:
                self.dispatch(task)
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
        elif action != 'wait':
            raise ValueError('Unknown Director action')
        if decision.get('mid_submit') is not None:
            if self.state['phase'] == 'closeout':
                raise ValueError('Closeout phase forbids staging new MID submissions')
            self.queue_director_mid(decision['mid_submit'])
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
            value['candidate'] = {'type': 'file', 'path': str(Path(self.state['selection']['path']).relative_to(self.root)),
                                  'validation': self.state['selection']['evaluation']}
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

    def evaluate_final_once(self):
        settings=self.config.get('final_evaluation')
        if not settings or self.state['status']!='completed' or not self.state.get('selection'):return
        folder=Path(settings['evidence']);folder.mkdir(parents=True,exist_ok=True)
        request={'candidate':self.state['selection']['path'],'workspace':str(self.root),
            'evidence':str(folder),'scope':'final','evaluation':settings['evaluation'],
            'deadline_epoch':self.config['budget']['deadline_epoch']}
        write_json(folder/'REQUEST.json',request)
        native=self.config['native'];source=Path(native['host_source'])
        command=[native.get('host_python',sys.executable),'-B',str(source/'rsi-host'),
                 'evaluate-candidate','--request',str(folder/'REQUEST.json')]
        outcome={'scope':'final','feedback_to_researcher':False}
        try:
            remaining=self.config['budget']['deadline_epoch']-time.time()
            if remaining<=0:raise TimeoutError('Original final-evaluation window exhausted')
            with (folder/'helper.log').open('a') as log:
                process=subprocess.Popen(command,stdout=log,stderr=log,start_new_session=True)
                try:code=process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    if not terminate_host_tree(source, process.pid, host_python=native.get('host_python')):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=3);raise
            receipt=folder/'RECEIPT.json'
            if code or not receipt.is_file():raise ValueError('Host final scorer failed; preserve its original evidence')
            outcome.update(status='evaluated',receipt=str(receipt))
        except (OSError,ValueError,TimeoutError,subprocess.TimeoutExpired) as error:
            outcome.update(status='failed',reason=str(error),evidence=str(folder))
        result=read_json(self.root/'RESULT.json');result['final_evaluation']=outcome
        write_json(self.root/'RESULT.json',result)

    def check_implementation(self):
        for name in ['director.py','director_native.py','director_budget.py','director_outcomes.py','mcp_binding.py','model_zoo.py','comp_repo.py']+(['task_api.py'] if self.config.get('solution_api') else []):
            if (self.root / 'implementation' / name).read_bytes() != (HERE / name).read_bytes():
                raise ValueError('Implementation changed since startup; preserve this run and use a new batch')
        if self.config['backend'] == 'native' or self.config.get('evaluation'):
            implementation = self.root / 'implementation'
            if not (implementation / 'HOST_IMPLEMENTATION.json').is_file():
                raise ValueError('Host implementation snapshot missing since startup')
            verify = subprocess.run(
                host_cli_command(
                    self.config['native']['host_source'],
                    'implementation-snapshot',
                    '--verify', str(implementation),
                    host_python=_host_python(self.config),
                ),
                capture_output=True,
                text=True,
            )
            if verify.returncode:
                raise ValueError('Host implementation changed since startup')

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
        if director and director['status'] == 'running':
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
                self.state['last_director_revision'] = -1
            self.save()

    def reject_decision(self, reason):
        self.state['last_rejection'] = {'reason': reason, 'revision': self.state['revision'], 'phase': self.state['phase'], 'epoch': time.time()}
        self.event('decision.rejected', self.state['last_rejection'])
        self.state['last_director_revision'] = -1
        self.save()

    def interrupt_director(self, reason):
        entry = self.state.get('director')
        if not entry or entry['status'] not in ('running', 'pending'):
            return
        if entry['status'] == 'running':
            process = self.processes.get(entry['owner'])
            stop_owned(entry, process)
            if process:
                process.wait(timeout=3)
        entry.pop('transport_retry_at', None)
        entry.update(status='superseded', reason=reason, ended_epoch=time.time())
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

    def close_gpu_jobs(self, name, workspaces=None):
        if self.config['backend']!='native' or not self.config['budget'].get('gpu_seconds'):
            return
        whole_group=workspaces is None
        workspaces=list(workspaces or [e['workspace'] for e in self.state['tasks'].values()])
        owners={tid for tid,e in self.state['tasks'].items() if e['workspace'] in workspaces}
        ledger=self.root/'control/GPU_BUDGET.json'
        if ledger.exists():
            # Replay/qualification workspaces also charge the originating owner.
            workspaces += [r['workspace'] for r in read_json(ledger).get('jobs',{}).values()
                           if r.get('reserved_seconds',0)>0 and (whole_group or r.get('owner') in owners)]
        workspaces=list(dict.fromkeys(w for w in workspaces if Path(w).exists()))
        if not workspaces:return
        output=self.root/'control'/name
        python=self.config['native'].get('host_python') or self.config['native'].get('python') or sys.executable
        argv=[python,str(Path(self.config['native']['host_source'])/'rsi-host'),
              'close-gpu-jobs','--output',str(output)]
        for workspace in workspaces:argv.extend(['--workspace',workspace])
        environment=self.config.get('mcp',{}).get('host_environment_file')
        if environment:argv.extend(['--environment-file',environment])
        try:
            result=subprocess.run(argv,capture_output=True,text=True,timeout=90)
            if result.returncode!=0 and not output.exists():
                write_json(output,{'status':'unknown','exit_code':result.returncode,
                    'stderr':(result.stderr or '')[-300:],
                    'reason':'Owned GPU reservations are retained until their terminal state is observed'})
            self.event('gpu.closeout',{'receipt':str(output),'exit_code':result.returncode})
            receipt=read_json(output) if output.exists() else {}
            return {'receipt':str(output),'exit_code':result.returncode,
                    'status':receipt.get('status'),'unknown_jobs':receipt.get('unknown_jobs')}
        except (OSError,subprocess.TimeoutExpired) as error:
            write_json(output,{'status':'unknown','error_type':type(error).__name__,
                'reason':'Owned GPU reservations are retained until their terminal state is observed'})
            return {'receipt':str(output),'status':'unknown','error_type':type(error).__name__}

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
            if not key:
                raise ValueError('Set KAGGLE_AUTO_API_KEY for the task-owned gateway')
            self.gateway_port = self.budget.start(key)
        try:
            if self.config['condition'] in ('S', 'I') and not self.state['tasks']:
                for task in self.config['independent_tasks']:
                    self.dispatch(task)
            while self.state['status'] == 'running':
                if self.stop_requested or (self.root / 'STOP').exists() or time.time() >= self.config['budget']['deadline_epoch']:
                    expired = time.time() >= self.config['budget']['deadline_epoch']
                    if expired and not self.stop_requested and not (self.root / 'STOP').exists() and self.promote_saved_selection():
                        self.event('selection.promoted_from_saved', {'reason': 'original_deadline', 'task_id': self.state['selection']['task_id']})
                        break
                    self.finish('budget_exhausted' if expired else 'failed',
                                'Original deadline reached' if expired else 'Interrupted' if self.stop_requested else 'User stop requested')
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
                    expired = time.time() >= entry['deadline_epoch']
                    exhausted = entry['owner'] in self.budget.denied_owners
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
                    if (self.budget.closeout_active() or (self.config.get('research_stop_policy') == 'fixed-deadline' and time.time() >= self.research_deadline())) and self.state['phase'] != 'closeout':
                        self.enter_closeout()
                    director = self.state.get('director')
                    if director and director['status'] in ('running', 'pending'):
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
                                if read_json(exit_path).get('exit_code') != 0:
                                    interruption=native_recovery_reason(director['evidence'])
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
                                # A limit may have been reached during this model response.
                                if (self.budget.closeout_active() or (self.config.get('research_stop_policy') == 'fixed-deadline' and time.time() >= self.research_deadline())) and self.state['phase'] != 'closeout':
                                    self.enter_closeout()
                                self.apply_decision(decision)
                            except ValueError as error:
                                self.reject_decision(str(error))
                            except (OSError, RuntimeError, KeyError, TypeError) as error:
                                if self.state['phase'] == 'closeout' and self.promote_saved_selection():
                                    self.event('selection.promoted_from_saved', {'reason': str(error), 'task_id': self.state['selection']['task_id']})
                                else:
                                    self.finish('failed', str(error))
                    active = any(e['status'] in ('running', 'pending', 'evaluating') for e in self.state['tasks'].values())
                    director = self.state.get('director')
                    if self.state['status'] == 'running' and (not director or director['status'] not in ('running', 'pending')):
                        waiting_for_closeout = (
                            self.state['phase'] == 'research' and
                            self.config.get('research_stop_policy') == 'fixed-deadline' and
                            time.time() < self.research_deadline() and
                            any(d.get('based_on_revision') == self.state['revision'] and
                                (d.get('action') == 'wait' or d.get('action') in ('finish','checkpoint') and d.get('idle_rationale'))
                                for d in self.state['decisions'].values()))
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
                    self.poll_mid_publisher()
                self.publish_live()
                time.sleep(.05)
        except Exception as error:
            self.event('controller.failed', {'error_type': type(error).__name__, 'reason': str(error),
                'traceback': traceback.format_exc()})
            self.finish('failed', type(error).__name__ + ': ' + str(error))
        finally:
            if self.mid_process is not None and self.mid_process.poll() is None:
                stop_owned({'pid': self.mid_process.pid, 'backend': 'subprocess'}, self.mid_process)
                try:
                    self.mid_process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                self.mid_process = None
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
            if director and director['status'] == 'pending':
                director.pop('transport_retry_at', None)
                director.update(status='stopped', reason=self.state.get('reason') or 'Controller closed the run',
                                ended_epoch=time.time())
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
