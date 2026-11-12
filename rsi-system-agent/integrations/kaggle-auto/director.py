"""Task-local S/I/D control using native CLI sessions and Host namespaces.

Research choices live in role instructions. This module owns dispatch identity,
isolated workspaces, one deadline/ledger, returns, and explicit final selection.
"""
import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from rsi_agent.bridge import METHOD_VERSIONS, process_identity, read_json, write_json
from rsi_agent.director_budget import ModelBudget
from rsi_agent.mcp_binding import prepare as prepare_mcp

HERE = Path(__file__).resolve().parent
ROLE_VERSION = 'director-executor-v2'
TERMINAL = {'completed', 'failed', 'blocked', 'budget_exhausted', 'stopped'}
TASK_FIELDS = {'id', 'question', 'hypothesis', 'startpoint', 'metrics', 'rules',
               'budget', 'return_conditions', 'boundaries'}
RETURN_FIELDS = {'schema_version', 'task_id', 'status', 'conclusion', 'reason',
                 'evidence_level', 'evaluation', 'negative_findings', 'artifacts', 'raw_records', 'candidate'}
HOST_FILES = {'ds41_namespace.py': 'control/housing-v3-ds41-20261023/ds41_namespace.py',
              'host_proxy.py': 'src/rsi_ml/proxy.py',
              'host_native_execution.py': 'src/rsi_ml/native_execution.py',
              'host_ds41_runtime.py': 'control/housing-v3-ds41-20261023/ds41_runtime.py'}


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate(config):
    if config.get('schema_version') != 1 or config.get('condition') not in ('S', 'I', 'D'):
        raise ValueError('Use schema_version 1 and condition S, I or D')
    if config.get('backend') not in ('native', 'simulation'):
        raise ValueError('Choose native or explicitly marked simulation backend')
    if type(config.get('max_executors')) is not int or not 1 <= config['max_executors'] <= 2:
        raise ValueError('First version supports one or two active executors')
    budget = config['budget']
    for key in ('deadline_epoch', 'model_requests', 'request_bytes', 'max_output_tokens'):
        if not positive(budget.get(key)):
            raise ValueError('Explicit positive whole-system budget required: ' + key)
    if any(type(budget[k]) is not int for k in ('model_requests', 'request_bytes', 'max_output_tokens')):
        raise ValueError('Request, byte and output limits must be integers')
    if budget.get('gpu_seconds') != 0:
        raise ValueError('GPU total-ledger binding is not implemented; this version requires gpu_seconds=0')
    if config.get('u_enabled', False):
        raise ValueError('U is disabled in architecture comparisons')
    reserve = config.get('closeout', {})
    for key in ('seconds', 'model_requests'):
        value = reserve.get(key, 0)
        if type(value) is not int or value < 0:
            raise ValueError('Closeout reserves must be nonnegative integers')
    if reserve and config['condition'] != 'D':
        raise ValueError('Director closeout reserve applies to D; S/I keep their own completion contract')
    if reserve.get('model_requests', 0) >= budget['model_requests'] or reserve.get('seconds', 0) >= budget['deadline_epoch'] - time.time():
        raise ValueError('Closeout reserve must fit inside this round total')
    if config['backend'] == 'native':
        if not config.get('authorization_ref'):
            raise ValueError('Native execution needs this task\'s budget authorization reference')
        for key in ('host_source', 'claude', 'python'):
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
            if checks.get('budget.' + key, {}).get('evidence') != budget[key]:
                raise ValueError('Preflight budget differs: ' + key)
    if config['condition'] in ('S', 'I'):
        tasks = config['independent_tasks']
        if len(tasks) != (1 if config['condition'] == 'S' else config['max_executors']):
            raise ValueError('S needs one task; I needs its declared independent instances')
        if config['condition'] == 'I' and config['selection'].get('mode') not in ('min', 'max'):
            raise ValueError('I selection needs a preregistered metric and min/max direction')
    return config


def snapshot(source, destination):
    """Freeze small research inputs, excluding environments and Git internals."""
    source, destination = Path(source).resolve(), Path(destination)
    if destination.exists():
        return
    def ignore(folder, names):
        ignored = {'.git', '.venv', '__pycache__'} & set(names)
        for name in set(names) - ignored:
            if (Path(folder) / name).is_symlink():
                raise ValueError('Put data/model symlinks in explicit readonly_paths: ' + str(Path(folder) / name))
        return ignored
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='input-copy-', dir=destination.parent) as staging:
        candidate = Path(staging) / 'complete'
        shutil.copytree(source, candidate, ignore=ignore)
        candidate.rename(destination)


def git_version(path):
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
    if entry.get('backend') == 'native':
        from rsi_agent.director_native import host_api
        host_api(entry['host_source']).terminate_tree(pid)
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


class Controller:
    def __init__(self, root, config=None, resume=False):
        self.root = Path(root).resolve()
        self.processes = {}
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
                if original != config:
                    raise ValueError('Resume configuration changed; the original deadline and conditions remain binding')
            self.state = read_json(self.root / 'STATE.json')
            self.check_implementation()
        else:
            if path.exists():
                raise ValueError('Existing run requires --resume; do not overwrite results')
            self.config = dict(validate(config), started_epoch=time.time())
            if self.config['backend'] == 'native':
                for path in self.config['native'].get('readonly_paths', []):
                    if self.root.is_relative_to(Path(path).resolve()):
                        raise ValueError('Readonly resource mapping would expose this run and sibling investigators')
            self.state = {'schema_version': 1, 'status': 'running', 'tasks': {}, 'decisions': {},
                          'director': None, 'revision': 0, 'last_director_revision': -1,
                          'director_invocations': 0, 'director_history': {}, 'phase': 'research'}
            write_json(path, self.config)
            self.prepare_inputs()
            self.save()
        self.budget = ModelBudget(self.root, self.config)
        for tid, entry in self.state['tasks'].items():
            self.budget.owner_limits[tid] = entry['task']['budget']
        (self.root / 'live').mkdir(exist_ok=True)
        self.publish_live(force=True)

    def prepare_inputs(self):
        inputs = self.root / 'inputs'
        inputs.mkdir()
        for key in ('p_path', 'm_path'):
            snapshot(self.config['inputs'][key], inputs / key)
        for i, source in enumerate(self.config['inputs'].get('history_paths', [])):
            snapshot(source, inputs / 'history' / str(i))
        snapshot(self.config['task']['startpoint'], inputs / 'startpoint')
        write_json(inputs / 'manifest.json', {'root': str(inputs), 'p_path': str(inputs / 'p_path'),
            'p_entrypoint': str(inputs / 'p_path/SKILL.md'), 'm_entrypoint': str(inputs / 'm_path/INDEX.md'),
            'm_path': str(inputs / 'm_path'), 'startpoint': str(inputs / 'startpoint'),
            'history_paths': [str(inputs / 'history' / str(i)) for i, _ in enumerate(self.config['inputs'].get('history_paths', []))]})
        for role in ('director', 'executor'):
            shutil.copyfile(HERE / f'{role}_role.md', inputs / f'{role}_role.md')
        implementation = self.root / 'implementation'
        implementation.mkdir()
        for name in ('director.py', 'director_native.py', 'director_budget.py', 'mcp_binding.py'):
            shutil.copyfile(HERE / name, implementation / name)
        if self.config['backend'] == 'native':
            host = Path(self.config['native']['host_source'])
            for target, source in HOST_FILES.items():
                shutil.copyfile(host / source, implementation / target)
        preflight = self.config.get('preflight_path')
        if preflight:
            shutil.copyfile(preflight, inputs / 'PREFLIGHT.json')
        write_json(self.root / 'VERSIONS.json', {
            'code_commit': git_version(HERE), 'methods': METHOD_VERSIONS,
            'p_source': self.config['inputs']['p_path'], 'm_source': self.config['inputs']['m_path'],
            'p_version': self.config['inputs']['p_version'], 'm_version': self.config['inputs']['m_version'],
            'role_version': ROLE_VERSION, 'roles': ['inputs/director_role.md', 'inputs/executor_role.md'],
            'method_delivery': 'exact frozen P/M entry text inline; readonly reference paths',
            'closeout': self.config.get('closeout', {}), 'director_feedback_protocol': 'revisioned supersession/v2',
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

    def publish_live(self, force=False):
        if not force and time.time() - self.last_live_publish < .5:
            return
        folder = self.root / 'live'
        folder.mkdir(exist_ok=True)
        write_json(folder / 'STATE.json', {'revision': self.state['revision'], 'phase': self.state['phase'],
            'status': self.state['status'], 'tasks': {tid: {'task': e['task'], 'status': e['status'], 'return': e.get('return')}
                for tid, e in self.state['tasks'].items()}, 'decisions': self.state['decisions'], 'generated_epoch': time.time()})
        write_json(folder / 'COST.json', {**self.budget_context(), 'view_only': True,
            'ledger_source': str(self.root / 'COST.json'), 'generated_epoch': time.time()})
        self.last_live_publish = time.time()

    def method_entries(self):
        inputs = self.root / 'inputs'
        return {name: {'path': str(path), 'version': self.config['inputs'][version], 'content': path.read_text()}
                for name, path, version in [('P', inputs / 'p_path/SKILL.md', 'p_version'),
                                             ('M', inputs / 'm_path/INDEX.md', 'm_version')]}

    def event(self, name, value):
        with (self.root / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps({'epoch': time.time(), 'type': name, **value}, ensure_ascii=False) + '\n')

    def dispatch(self, task):
        if not TASK_FIELDS <= task.keys():
            raise ValueError('Incomplete task contract')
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
        occupied = sum(e['status'] in ('pending', 'running') for e in self.state['tasks'].values())
        if occupied >= self.config['max_executors']:
            raise ValueError('Active executor limit reached')
        if not positive(task['budget'].get('seconds')):
            raise ValueError('Every executor needs a bounded allocation within the parent deadline')
        for key in ('model_requests', 'request_bytes'):
            limit = task['budget'].get(key)
            if limit is not None and (type(limit) is not int or limit <= 0 or limit > self.config['budget'][key]):
                raise ValueError('Executor allocation exceeds the whole-system budget: ' + key)
            if self.config['condition'] == 'I' and limit != self.config['budget'][key] // self.config['max_executors']:
                raise ValueError('I instances require fixed equal request/byte allocations without transfer')
        allowed = {str(Path(self.config['task']['startpoint']).resolve()): self.root / 'inputs/startpoint'}
        allowed[str(self.root / 'inputs/startpoint')] = self.root / 'inputs/startpoint'
        # A new route can start from the common baseline or a returned artifact, never an implicit best.
        for entry in self.state['tasks'].values():
            result = entry.get('return', {})
            if result.get('candidate'):
                path = Path(result['candidate']['path'])
                allowed[str(path.parent)] = path.parent
        source = str(Path(task['startpoint']).resolve())
        if source not in allowed:
            raise ValueError('Startpoint is not a common input or an explicitly returned candidate directory')
        entry = {'task': task, 'status': 'pending', 'source': str(allowed[source]),
                 'session': str(uuid.uuid4()), 'workspace': str(self.root / 'tasks' / tid / 'workspace')}
        occupied_slots = {e.get('cpu_slot') for e in self.state['tasks'].values() if e['status'] in ('pending', 'running')}
        entry['cpu_slot'] = next(slot for slot in range(self.config['max_executors']) if slot not in occupied_slots)
        self.state['tasks'][tid] = entry
        self.budget.owner_limits[tid] = task['budget']
        self.save()  # Ownership is durable before launching anything.
        self.event('dispatch', {'task': task})

    def start(self, owner, role, workspace, prompt, output, entry, fixture=None):
        evidence = self.root / 'native' / owner
        evidence.mkdir(parents=True, exist_ok=True)
        spec = {'backend': self.config['backend'], 'owner': owner, 'role': role,
                'workspace': str(workspace), 'output': str(output), 'evidence': str(evidence),
                'session': entry['session'], 'model': self.config['model']['name'],
                'cpu_slot': entry.get('cpu_slot', 0),
                'native': self.config.get('native', {}), 'prompt': prompt,
                'gateway_port': self.gateway_port, 'max_output_tokens': self.config['budget']['max_output_tokens'],
                'deadline_epoch': entry['deadline_epoch'], 'readonly': [str(self.root / 'inputs')],
                'fixture': fixture}
        if self.config['backend'] == 'native':
            spec['expected_host_commit'] = read_json(self.root / 'VERSIONS.json')['host_commit']
            connection = prepare_mcp(workspace, self.config, entry['deadline_epoch'], self.config['native']['host_source'])
            entry['deadline_epoch'] = connection.pop('effective_deadline_epoch', entry['deadline_epoch'])
            spec['deadline_epoch'] = entry['deadline_epoch']
            spec.update(connection)
        if role == 'director':
            spec['readonly'].append(str(self.root / 'live'))
            spec['readonly'] += [e['workspace'] for e in self.state['tasks'].values() if e['status'] in TERMINAL]
            spec['readonly'] += [e['evidence'] for e in self.state['tasks'].values() if e['status'] in TERMINAL]
        write_json(evidence / 'SPEC.json', spec)
        self.budget.owner_phases[owner] = entry.get('phase', 'research')
        command = [sys.executable, '-m', 'rsi_agent.director_native', str(evidence / 'SPEC.json')]
        with (evidence / 'helper.log').open('a') as log:
            process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
        entry.update(pid=process.pid, process_identity=process_identity(process.pid), status='running',
                     owner=owner, output=str(output), evidence=str(evidence), backend=self.config['backend'],
                     host_source=self.config.get('native', {}).get('host_source'))
        self.processes[owner] = process
        self.save()

    def start_pending(self):
        for tid, entry in self.state['tasks'].items():
            if entry['status'] != 'pending':
                continue
            work = Path(entry['workspace'])
            snapshot(entry['source'], work)
            write_json(work / 'TASK.json', entry['task'])
            entry['deadline_epoch'] = min(self.config['budget']['deadline_epoch'],
                                          time.time() + entry['task']['budget']['seconds'])
            if self.config['condition'] == 'D' and self.config.get('closeout', {}).get('seconds', 0):
                entry['deadline_epoch'] = min(entry['deadline_epoch'], self.config['budget']['deadline_epoch'] - self.config['closeout']['seconds'])
            context = {'task': entry['task'], 'global_task': self.config['task'],
                       'inputs': read_json(self.root / 'inputs/manifest.json'), 'execution_startpoint': str(work),
                       'return_path': str(work / 'RETURN.json'), 'remaining_budget': self.budget_context(),
                       'frozen_method_entries': self.method_entries(),
                       'deadline_epoch': entry['deadline_epoch'], 'condition': self.config['condition']}
            # I never receives other investigators' current findings or per-role metadata.
            if self.config['condition'] == 'I':
                context['remaining_budget'] = {'allocation': entry['task']['budget'],
                                               'deadline_epoch': entry['deadline_epoch']}
            prompt = (self.root / 'inputs/executor_role.md').read_text() + '\n' + json.dumps(context, ensure_ascii=False)
            fixture = self.config.get('simulation', {}).get('tasks', {}).get(tid)
            self.start(tid, 'executor', work, prompt, work / 'RETURN.json', entry, fixture)

    def start_director(self):
        number = self.state['director_invocations']
        self.state['director_invocations'] += 1
        owner = 'director-' + str(number)
        work = self.root / 'director' / owner
        work.mkdir(parents=True, exist_ok=True)
        feedback = {tid: {'task': e['task'], 'status': e['status'], 'return': e.get('return')}
                    for tid, e in self.state['tasks'].items()}
        context = {'task': self.config['task'], 'inputs': read_json(self.root / 'inputs/manifest.json'),
                   'feedback': feedback, 'remaining_budget': self.budget_context(),
                   'frozen_method_entries': self.method_entries(), 'revision': self.state['revision'],
                   'phase': self.state['phase'], 'closeout': self.config.get('closeout', {}),
                   'live_state_path': str(self.root / 'live/STATE.json'),
                   'live_budget_path': str(self.root / 'live/COST.json'),
                   'previous_decisions': self.state['decisions'], 'last_rejection': self.state.get('last_rejection'),
                   'deadline_epoch': self.config['budget']['deadline_epoch'],
                   'max_executors': self.config['max_executors'], 'decision_path': str(work / 'DECISION.json')}
        prompt = (self.root / 'inputs/director_role.md').read_text() + '\n' + json.dumps(context, ensure_ascii=False)
        entry = {'session': str(uuid.uuid4()), 'deadline_epoch': self.config['budget']['deadline_epoch'],
                 'feedback_revision': self.state['revision'], 'phase': self.state['phase'], 'started_epoch': time.time()}
        self.state['director'] = entry
        self.state['last_director_revision'] = self.state['revision']
        fixture = None
        if self.config['backend'] == 'simulation':
            fixture = self.config['simulation']['decisions'][str(self.state['revision'])]
        self.start(owner, 'director', work, prompt, work / 'DECISION.json', entry, fixture)

    def budget_context(self):
        limits = self.config['budget']
        reserve = self.config.get('closeout', {})
        research_deadline = limits['deadline_epoch'] - reserve.get('seconds', 0)
        return {'limits': limits, 'spent': {k: self.budget.data[k] for k in
            ('model_requests', 'request_bytes', 'input_tokens', 'output_tokens', 'cost_usd')},
            'remaining': {'model_requests': max(0, limits['model_requests'] - self.budget.data['model_requests']),
                          'request_bytes': max(0, limits['request_bytes'] - self.budget.data['request_bytes']),
                          'seconds': max(0, limits['deadline_epoch'] - time.time())},
            'phase': self.state['phase'], 'closeout': self.config.get('closeout', {}),
            'research_remaining': {
                'model_requests': max(0, limits['model_requests'] - reserve.get('model_requests', 0) - self.budget.data['model_requests']) if self.state['phase'] == 'research' else 0,
                'seconds': max(0, research_deadline - time.time()) if self.state['phase'] == 'research' else 0},
            'research_deadline_epoch': research_deadline,
            'source': str(self.root / 'live/COST.json')}

    def collect_return(self, tid, entry, reason=None):
        path = Path(entry['output'])
        try:
            exit_record = read_json(Path(entry['evidence']) / 'EXIT.json')
            if exit_record.get('exit_code') != 0:
                raise ValueError('Native execution failed; preserve any partial artifact')
            result = read_json(path)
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
                if result['status'] == 'completed' and any(not isinstance(result['evaluation'][k], dict) or
                        not result['evaluation'][k] for k in ('config', 'results')):
                    raise ValueError('Completed candidate has no recorded evaluation configuration/results')
                value = Path(candidate['path'])
                value = value if value.is_absolute() else Path(entry['workspace']) / value
                value = value.resolve()
                if not value.is_relative_to(Path(entry['workspace'])) or not value.is_file():
                    raise ValueError('Candidate is not an artifact in the owned workspace')
                candidate['path'] = str(value)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            result = failure(tid, reason or f'Execution/return failure ({type(error).__name__}): {error}; raw output is preserved',
                             'budget_exhausted' if reason == 'allocation_deadline' else 'failed')
        if reason:
            result = {**result, 'status': 'budget_exhausted' if reason in ('allocation_deadline', 'model_allocation_exhausted', 'original_deadline', 'research_window_closed') else 'failed', 'reason': reason}
        result['backend'] = self.config['backend']
        result['native_records'] = entry['evidence']
        write_json(self.root / 'tasks' / tid / 'RETURN.json', result)
        entry.update(status=result['status'], **{'return': result})
        self.state['revision'] += 1
        self.save()
        self.event('return', {'task_id': tid, 'return': result})

    def choose(self, tid, path):
        entry = self.state['tasks'][tid]
        result = entry.get('return', {})
        candidate = result.get('candidate')
        if result.get('status') != 'completed' or not candidate or str(Path(path).resolve()) != candidate['path']:
            raise ValueError('Final selection must identify a completed, returned candidate')
        if self.state.get('selection'):
            if self.state['selection']['task_id'] != tid or self.state['selection']['source'] != str(path):
                raise ValueError('Final candidate is already locked')
            self.finish('completed')
            return
        # Freeze selected bytes before any final evaluator may read them.
        target = self.root / 'selected' / Path(path).name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
        target.chmod(0o400)
        self.state['selection'] = {'task_id': tid, 'path': str(target), 'source': str(path),
                                   'locked_epoch': time.time(), 'evaluation': result['evaluation']}
        self.finish('completed')

    def apply_decision(self, decision):
        if not {'id', 'action', 'reason', 'evidence_refs', 'based_on_revision'} <= decision.keys():
            raise ValueError('Incomplete Director decision')
        prior = self.state['decisions'].get(decision['id'])
        if prior:
            if prior != decision:
                raise ValueError('Decision id already identifies different work')
            return
        if type(decision['based_on_revision']) is not int or decision['based_on_revision'] != self.state['revision']:
            raise ValueError('Stale Director decision: feedback revision changed')
        action = decision['action']
        if self.state['phase'] == 'closeout' and action not in ('finish', 'stop'):
            raise ValueError('Closeout requires finish or stopping existing work; no new research')
        admission_revision = self.state['revision']
        admission_budget = self.budget_context()
        if action == 'dispatch':
            for task in decision['tasks']:
                self.dispatch(task)
        elif action == 'stop':
            for tid in decision['task_ids']:
                entry = self.state['tasks'][tid]
                if entry['status'] == 'running':
                    stop_owned(entry, self.processes.get(entry.get('owner')))
                    self.collect_return(tid, entry, 'Director stopped this line')
        elif action == 'finish':
            chosen = decision.get('candidate')
            if chosen:
                self.choose(chosen['task_id'], chosen['path'])
            else:
                self.finish('failed', 'Director finished without a valid candidate')
        elif action != 'wait':
            raise ValueError('Unknown Director action')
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
        if self.state.get('selection'):
            value['candidate'] = {'type': 'file', 'path': str(Path(self.state['selection']['path']).relative_to(self.root)),
                                  'validation': self.state['selection']['evaluation']}
            value['platform_delivery_verified'] = False
        if reason:
            value['error'] = {'code': reason}
        write_json(self.root / 'RESULT.json', value)

    def check_implementation(self):
        for name in ('director.py', 'director_native.py', 'director_budget.py', 'mcp_binding.py'):
            if (self.root / 'implementation' / name).read_bytes() != (HERE / name).read_bytes():
                raise ValueError('Implementation changed since startup; preserve this run and use a new batch')
        if self.config['backend'] == 'native':
            source = Path(self.config['native']['host_source'])
            for target, relative in HOST_FILES.items():
                if (self.root / 'implementation' / target).read_bytes() != (source / relative).read_bytes():
                    raise ValueError('Host execution implementation changed since startup')

    def recover(self):
        self.check_implementation()
        if self.state['status'] != 'running':
            return
        for tid, entry in self.state['tasks'].items():
            if entry['status'] == 'running':
                if process_identity(entry.get('pid', -1)) == entry.get('process_identity') and entry.get('process_identity'):
                    raise ValueError('Original owned process is still alive; stop it before resuming')
                self.collect_return(tid, entry, None if Path(entry['output']).exists() else 'Interrupted; explicit redispatch needs a new task id')
        director = self.state.get('director')
        if director and director['status'] == 'running':
            if process_identity(director.get('pid', -1)) == director.get('process_identity') and director.get('process_identity'):
                raise ValueError('Original Director process is still alive')
            if Path(director['output']).exists():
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
        if not entry or entry['status'] != 'running':
            return
        process = self.processes.get(entry['owner'])
        stop_owned(entry, process)
        if process:
            process.wait(timeout=3)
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
                result = failure(tid, 'Research window closed before launch', 'budget_exhausted')
                entry.update(status=result['status'], **{'return': result})
                write_json(self.root / 'tasks' / tid / 'RETURN.json', result)
                self.state['revision'] += 1
        self.event('closeout', {'budget': self.budget_context()})
        self.state['last_director_revision'] = -1
        self.save()

    def run(self):
        self.recover()
        if self.state['status'] != 'running':
            if not (self.root / 'RESULT.json').exists():
                self.finish(self.state['status'], self.state.get('reason'))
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
                    self.finish('budget_exhausted' if expired else 'failed',
                                'Original deadline reached' if expired else 'Interrupted' if self.stop_requested else 'User stop requested')
                    break
                for tid, entry in self.state['tasks'].items():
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
                if self.config['condition'] == 'D':
                    if self.budget.closeout_active() and self.state['phase'] != 'closeout':
                        self.enter_closeout()
                    director = self.state.get('director')
                    if director and director['status'] == 'running':
                        process = self.processes.get(director['owner'])
                        done = process and process.poll() is not None
                        if not done and (director['feedback_revision'] != self.state['revision'] or director['phase'] != self.state['phase']):
                            self.interrupt_director('new_return_or_phase')
                        elif director['owner'] in self.budget.denied_owners:
                            self.finish('budget_exhausted', 'Whole-system model budget exhausted during Director turn')
                            break
                        elif done:
                            director['status'] = 'completed'
                            try:
                                if read_json(Path(director['evidence']) / 'EXIT.json').get('exit_code') != 0:
                                    raise RuntimeError('Director native execution failed; any raw output is retained')
                                decision = read_json(director['output'])
                                # A limit may have been reached during this model response.
                                if self.budget.closeout_active() and self.state['phase'] != 'closeout':
                                    self.enter_closeout()
                                self.apply_decision(decision)
                            except ValueError as error:
                                self.reject_decision(str(error))
                            except (OSError, RuntimeError, KeyError, TypeError) as error:
                                self.finish('failed', str(error))
                    active = any(e['status'] in ('running', 'pending') for e in self.state['tasks'].values())
                    director = self.state.get('director')
                    if self.state['status'] == 'running' and (not director or director['status'] != 'running'):
                        if self.state['revision'] != self.state['last_director_revision']:
                            self.start_director()
                        elif not active:
                            self.finish('failed', 'Director left no active work or final candidate')
                elif self.state['tasks'] and all(e['status'] in TERMINAL for e in self.state['tasks'].values()):
                    candidates = [(tid, e['return']) for tid, e in self.state['tasks'].items()
                                  if e.get('return', {}).get('status') == 'completed' and e['return'].get('candidate')]
                    if self.config['condition'] == 'I':
                        rule = self.config['selection']
                        scored = [(tid, r, r['evaluation']['results'].get(rule['metric'])) for tid, r in candidates
                                  if isinstance(r['evaluation']['results'], dict)]
                        scored = [x for x in scored if type(x[2]) in (int, float) and math.isfinite(x[2])]
                        scored.sort(key=lambda x: ((-x[2] if rule['mode'] == 'max' else x[2]), x[0]))
                        candidates = [(tid, r) for tid, r, _ in scored]
                    if candidates:
                        self.choose(candidates[0][0], candidates[0][1]['candidate']['path'])
                    else:
                        self.finish('failed', 'No completed candidate under preregistered selection rule')
                if self.state['status'] == 'running' and self.state['phase'] == 'research':
                    self.start_pending()
                self.publish_live()
                time.sleep(.05)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            self.finish('failed', type(error).__name__ + ': ' + str(error))
            self.event('controller.failed', {'error_type': type(error).__name__, 'reason': str(error)})
        finally:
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
