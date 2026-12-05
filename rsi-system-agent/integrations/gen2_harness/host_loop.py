"""Trusted single-run Host. Researchers choose their own order of work."""
from dataclasses import asdict, replace
import json
from math import isfinite
from pathlib import Path
import subprocess
from threading import Lock
import time
from uuid import uuid4

from .budget import BudgetExpired, judge_call, native_limit
from .contracts import (
    PREDICTION_FIELDS, Artifact, Candidate, Evidence, artifact_hash, artifact_kind, check_return,
    digest, experiment_notes, freeze_evidence, stage_artifact, stored_path, verify_delivery,
)
from .gates import check_portfolio, check_split, require, split_configuration
from .ledger import Ledger, write_json
from .measurements import check_evidence, conservative_evidence, verdict
from .ops_wiring import OpsConfig, OpsWiring
from .presets import HOST_TOOLS_EXTENSION, PI_COMMAND
from .sandbox import MountPolicy, SandboxConfig


def research_cost(row):
    if row['kind'] in ('evaluate', 'tool', 'reuse', 'ops') or row['kind'] == 'judge' and row['mode'] == 'probe':
        return row['seconds'] - row.get('overlap_seconds', 0)
    return 0


class Host:
    def __init__(self, root, lock, evaluator, split, deadline, *, opening, launch_config, error_ids, research_refs,
                 min_effect, budget_seconds, clock=time.time, split_options=None, extra_mounts=None,
                 ops_config=OpsConfig(), mount_aliases=(), max_remeasurements=2, run_state=None, env_root=None):
        require(evaluator.entry == lock.entry and evaluator.target_ruler != evaluator.proxy_ruler and
                min_effect > 0 and budget_seconds > 0 and all(isfinite(x) for x in (min_effect, budget_seconds)),
                'invalid Host ruler or budget')
        lock.verify()
        self.root, self.lock, self.evaluator, self.deadline = Path(root).resolve(), lock, evaluator, deadline
        self.error_ids, self.research_refs = frozenset(error_ids), dict(research_refs)
        self.min_effect, self.budget, self.clock = min_effect, budget_seconds, clock
        self.launch_config = launch_config
        self.run_state, self.env_root = run_state, env_root
        if run_state:
            require(deadline == run_state.deadline and budget_seconds == run_state.data['budget_seconds'],
                    'Host clock differs from the persisted run')
        self.evaluation_lock = Lock()
        require(type(max_remeasurements) is int and max_remeasurements >= 0, 'invalid re-measurement limit')
        self.max_remeasurements = max_remeasurements
        self.mount_aliases = tuple(Path(path).resolve(strict=True) for path in mount_aliases)
        self.ops = OpsWiring(self, ops_config)
        self.default_live_tools = (self.ops.config.mode == 'live' and launch_config.executor == 'pi'
                                   and 'host-tools' not in launch_config.pi_preset.extension_groups)
        if self.default_live_tools:
            preset = launch_config.pi_preset
            launch_config = replace(launch_config, pi_preset=replace(
                preset, extension_groups=(*preset.extension_groups, 'host-tools')))
            self.launch_config = launch_config
        self.pi_mounts, self.pi_skills, self.pi_extensions = ({}, (), ())
        self.pi_forbidden = ()
        if launch_config.executor == 'pi':
            self.pi_mounts, self.pi_skills, self.pi_extensions = launch_config.pi_preset.resources()
            self.pi_forbidden = launch_config.pi_preset.excluded_roots()
        policy = lock.path.with_name('REPLAY_POLICY.json')
        self.mount_policy = None
        policy_locked = policy.relative_to(lock.root).as_posix() in dict(lock.files)
        if policy_locked or policy.exists() or extra_mounts:
            require(policy_locked, 'replay mounts require a sealed policy')
            require(self.ops.config.mode in ('blind', 'replay'), 'sealed replay policy prohibits live operations')
            self.mount_policy = MountPolicy.replay(lock.root, json.loads(policy.read_bytes()),
                                                   extras=self._runtime_mounts(extra_mounts))
        self.opening = opening.bind(lock, split)
        options = split_configuration(split_options)
        binding = dict(lock=lock.version, deadline=asdict(deadline), effect=min_effect, budget=budget_seconds,
                       errors=sorted(self.error_ids), research=dict(self.research_refs), inputs=self.opening,
                       split_options=options, launch=asdict(launch_config), ops=asdict(self.ops.config),
                       rulers=[evaluator.target_ruler, evaluator.proxy_ruler], evidence_source=evaluator.source,
                       mount_aliases=self.mount_aliases, max_remeasurements=max_remeasurements)
        if run_state:
            # These resources belong to the current machine and are rebound on resume.
            for field in ('python_env', 'preferred_gpu_host'):
                binding['launch'].pop(field)
            binding['launch']['gpu_policy'] = {'policy': launch_config.gpu_policy.policy}
            binding.pop('mount_aliases')
        if self.mount_policy:
            binding['mounts'] = asdict(self.mount_policy)
        binding = json.loads(json.dumps(binding, default=str))
        self.ledger = Ledger(self.root)
        try:
            starts = self.ledger.of('start')
            if starts:
                require(starts[0]['binding'] == binding, 'cannot change a started run’s ruler, budget or inputs')
                self.split_report = starts[0]['split']
            else:
                self.split_report = check_split(*split, **options)
                self.ledger.log('start', binding=binding, split=self.split_report)
            self.lines = {row['id']: row for row in self.ledger.of('line')}
            self.research_refs.update({ref['id']: ref['error_id'] for row in self.lines.values() for ref in row['refs']})
            self.records = {row['Candidate']['id']: row for row in self.ledger.of('evaluate') if row['Candidate']}
            self.promotions = {row['id']: row for row in self.ledger.of('promote')}
            for name in ('artifacts', 'promoted'):
                (self.root / name).mkdir(exist_ok=True)
            if final := self.ledger.of('final'):
                write_json(self.root / 'FINAL_SELECTION_RECEIPT.json', final[-1])
                self.ops.finish_round()
            else:
                self._fallback()
        except BaseException:
            self.ledger.ownership.close()
            raise

    def _phase(self, expected):
        require(not self.ledger.of('final') and self.deadline.phase(self.clock()) == expected,
                f'operation requires {expected} window')
        if expected == 'research':
            require(not self.ledger.of('seal_window'), 'research is closed')
        else:
            self._open_closeout()

    def _open_closeout(self):
        if not self.ledger.of('seal_window'):
            if slot := self.active_exploration():
                self.ledger.log('release', slot_id=slot['id'])
            self.ledger.log('seal_window')

    def remaining(self):
        spent = sum(map(research_cost, self.ledger.events))
        return max(0, min(self.deadline.freeze_at - self.clock(), self.budget - spent))

    def _research_budget(self):
        self._phase('research')
        remaining = self.remaining()
        if not remaining:
            self._fallback()
            raise ValueError('research budget exhausted')
        return remaining

    def _left(self, end, slot=None):
        window = min(self.deadline.freeze_at, slot['until']) if slot else self.deadline.freeze_at
        return max(0, min(end - time.monotonic(), window - self.clock()))

    def _runtime_mounts(self, readonly):
        readonly = readonly or {}
        require(all(readonly[name] == self.pi_mounts[name] for name in readonly.keys() & self.pi_mounts.keys()),
                'sandbox mount conflicts with the frozen Pi preset')
        return {**readonly, **self.pi_mounts}

    def sandbox_config(self, work, state, gateway, *, readonly=None, tools_socket: Path | None = None, scratch=None):
        policy = self.mount_policy
        require(policy is None or readonly is None or readonly == policy.readonly,
                'sandbox mounts differ from the sealed Host policy')
        mounts = policy.readonly if policy else self._runtime_mounts(readonly)
        grader = (self.lock.path.parent,) if self.lock.path.parent != self.lock.root else (self.lock.root / self.lock.entry,)
        denied = (self.root, self.lock.path, *grader, *self.pi_forbidden,
                  *(policy.forbidden if policy else ()))
        return self.ops.sandbox(SandboxConfig(work, state, mounts, gateway, denied, policy.patterns if policy else (),
                                              python_env=self.launch_config.python_env, mount_aliases=self.mount_aliases,
                                              gpu_policy=self.launch_config.gpu_policy, tools_socket=tools_socket,
                                              limits=self.launch_config.resources, scratch=scratch,
                                              runtime_contract=self.launch_config.runtime_contract))

    def launch(self, executor, role, config, *, slot_id=None, execution_id=None):
        started = time.monotonic()
        end = started + self._research_budget()
        require(any(not row['Candidate']['parent'] and row['status'] != 'invalid' for row in self.records.values()),
                'launch requires a verified frozen T0')
        slot = self._slot(slot_id)
        engine = getattr(executor, 'engine', None)
        require(self.launch_config.executor in (None, engine), 'executor differs from the Host launch binding')
        expected = self.sandbox_config(config.workspace, config.private_state, config.gateway_socket,
                                       readonly=config.readonly, tools_socket=config.tools_socket, scratch=config.scratch)
        config = replace(expected, forbidden=tuple(dict.fromkeys((*expected.forbidden, *config.forbidden))),
                         forbidden_patterns=tuple(dict.fromkeys((*expected.forbidden_patterns, *config.forbidden_patterns))))
        if self.launch_config.executor == 'pi':
            extensions = self.pi_extensions
            if self.default_live_tools and config.tools_socket is None:
                extensions = tuple(path for path in extensions if path != HOST_TOOLS_EXTENSION)
            require(role.command == PI_COMMAND and role.skills in ((), self.pi_skills) and
                    role.extensions in ((), extensions), 'Pi role differs from the frozen runtime and resource preset')
            role = replace(role, skills=self.pi_skills, extensions=extensions)
        prompt, help_id = self.ops.prepare_prompt(role.prompt)
        role = replace(role, prompt=prompt)
        binding = dict(engine=engine, private_state=str(config.private_state.resolve()), usage_owner=self.ops.usage_owner(),
                       help_request_id=help_id)
        return self._execute(executor, role.prompt, lambda limit: executor.isolated_launch(replace(role, timeout=limit), config),
                             started, end, slot, config.workspace.resolve(), binding, timeout=role.timeout,
                             online=config.tools_socket is not None, execution_id=execution_id, role=role.name)

    def resume(self, executor, session_id, prompt, *, slot_id=None, timeout=float('inf'), execution_id=None):
        started = time.monotonic()
        end = started + self._research_budget()
        turn = next((row for row in self.ledger.of('tool') if row.get('session_id') == session_id), None)
        turn = turn or (self.run_state.session(session_id) if self.run_state else None)
        require(turn and turn['slot_id'] == slot_id, 'resume requires the session’s original Host slot')
        require(turn.get('engine') == getattr(executor, 'engine', None), 'resume requires the session’s original executor')
        binding = {key: turn.get(key) for key in ('engine', 'private_state')}
        binding['usage_owner'] = turn.get('usage_owner') or self.ops.usage_owner()
        prompt, binding['help_request_id'] = self.ops.prepare_prompt(prompt)
        if self.ops.python_env is not None:
            executor.bind_python_env(self.ops.python_env)
        return self._execute(executor, prompt, lambda limit: executor.resume(session_id, prompt, timeout=limit),
                             started, end, self._slot(slot_id), Path(turn['workspace']), binding, timeout=timeout,
                             online=turn.get('online_tools', False), execution_id=execution_id)

    def _execute(self, executor, prompt, run, started, end, slot, workspace, binding, *, timeout, online,
                 execution_id=None, role=None):
        execution_id = execution_id or uuid4().hex
        online_from = len(self.ledger.events) if online else None
        begin = getattr(executor, 'begin_execution', None)
        recover = getattr(executor, 'recover_receipt', None)
        if begin:
            begin(execution_id, prompt, role)
        if self.run_state:
            self.run_state.update(workspace=str(workspace), online_tools=online)
            self.run_state.track_session(getattr(executor, 'session_id', None), engine=binding['engine'],
                                         private_state=binding['private_state'], slot_id=slot['id'] if slot else None)
        receipt = {}
        try:
            self.lock.verify()
            limit = min(self._left(end, slot), timeout, self.launch_config.turn_seconds or float('inf'))
            with native_limit(limit):
                receipt = run(limit)
                require(isinstance(receipt, dict) and receipt.get('status') in ('ok', 'invalid'),
                        'executor returned an invalid receipt')
            if not self._left(end, slot):
                raise BudgetExpired('native turn exceeded Host budget')
        except (BudgetExpired, subprocess.TimeoutExpired):
            receipt = recover('timeout', exit_code=124) if recover else {
                **receipt, 'status': 'invalid', 'reason': 'timeout', 'exit_code': 124}
        except Exception as exc:
            reason = type(exc).__name__
            receipt = recover(reason) if recover else {'status': 'invalid', 'reason': reason}
            self._tool_receipt(execution_id, slot, workspace, started, receipt, binding, online_from)
            raise
        return self._tool_receipt(execution_id, slot, workspace, started, receipt, binding, online_from)

    def _tool_receipt(self, execution_id, slot, workspace, started, receipt, binding, online_from):
        slot_id = slot['id'] if slot else None
        with self.evaluation_lock:
            seconds = time.monotonic() - started
            if online_from is not None:
                overlap = sum(map(research_cost, self.ledger.events[online_from:]))
                binding = {**binding, 'online_tools': True, 'overlap_seconds': min(seconds, overlap)}
            self.ledger.log('tool', status=receipt['status'], seconds=seconds,
                            invocation=self.ops.invocation, exit_code=receipt.get('exit_code'),
                            **{key: receipt.get(key) for key in
                               ('input_tokens', 'latest_usage', 'started_at', 'finished_at', 'gpu_index')},
                            transcript=receipt.get('transcript'), session_id=receipt.get('session_id'), workspace=str(workspace),
                            reason=receipt.get('reason', 'timeout' if receipt.get('exit_code') == 124 else None),
                            slot_id=slot_id, execution_id=execution_id, auth_mode=self.launch_config.auth_mode, **binding)
            if receipt['status'] == 'ok' and binding.get('help_request_id'):
                self.ops.help.mark_resumed(binding['help_request_id'])
            if self.run_state:
                self.run_state.track_session(receipt.get('session_id'), engine=binding['engine'],
                                             private_state=binding['private_state'], slot_id=slot_id)
            self._fallback()
        return {**receipt, 'seconds': seconds, 'execution_id': execution_id, 'slot_id': slot_id}

    def cold_restart(self, telemetry):
        stalled = telemetry['stalled_rounds']
        tokens, baseline = telemetry.get('input_tokens'), telemetry.get('baseline_input_tokens')
        if stalled >= 2 and (tokens > 1.5 * baseline if tokens and baseline else stalled % 2 == 0):
            self.ledger.log('cold_restart', **telemetry)
            return True
        return False

    def line(self, id, *, parent=None, error_id=None, origin='internal', source=None, ablation=False, refs=(),
             competing_explanation=None, revisit_when=None):
        self._research_budget()
        notes = experiment_notes(dict(competing_explanation=competing_explanation, revisit_when=revisit_when))
        require(id not in self.lines and (parent is None and not self.lines or
                parent in self.records and self.records[parent]['status'] != 'invalid'), 'line requires its verified parent')
        require(error_id is None or error_id in self.error_ids, 'line must address a measured residual')
        require(origin in {'public', 'internal'} and (origin != 'public' or source and not ablation) and
                (not ablation or parent is not None), 'invalid provenance or ablation control')
        for ref in refs:
            require(not set(ref) - {'id', 'error_id', 'source'} and ref.get('id') and ref.get('error_id') == error_id
                    and (self.research_refs.get(ref['id']) == error_id or
                         (ref['id'] not in self.research_refs and ref.get('source'))),
                    'research reference does not address the line’s error')
        self.ledger.log('line', id=id, parent=parent, error_id=error_id, origin=origin, source=source,
                        ablation=ablation, refs=list(refs), opportunities=['research:' + ref['id'] for ref in refs], **notes)
        self.lines[id] = self.ledger.events[-1]
        self.research_refs.update({ref['id']: error_id for ref in refs})

    def active_exploration(self):
        history = [row for row in self.ledger.events if row['kind'] in {'explore', 'release'}]
        if not history or history[-1]['kind'] == 'release':
            return None
        slot = history[-1]
        if self.clock() >= slot['until'] or not self.remaining():
            self.ledger.log('release', slot_id=slot['id'])
            return None
        return slot

    def _slot(self, slot_id):
        if slot_id is None:
            return None
        slot = self.active_exploration()
        require(slot and slot['id'] == slot_id, 'exploration slot has expired or is inactive')
        return slot

    def explore(self, line_id, mechanism, probe, *, seconds):
        remaining = self._research_budget()
        require(self.active_exploration() is None, 'exploration slot is in use')
        line = self.lines[line_id]
        require(line['parent'] and mechanism.strip() and probe.strip() and 0 < seconds <= remaining,
                'exploration needs a parent, different mechanism and affordable probe')
        ancestor = line['parent']
        while ancestor:
            rec = self.records[ancestor]
            require(rec['mechanism'] != mechanism, 'exploration repeats an ancestor mechanism')
            ancestor = rec['Candidate']['parent']
        parent = self._identity(self.records[line['parent']])
        require(not any(row['parent_identity'] == parent and row['mechanism'] == mechanism
                        for row in self.ledger.of('explore')), 'exploration repeats a probe from the same parent')
        slot_id = uuid4().hex
        self.ledger.log('explore', id=slot_id, line=line_id, parent=line['parent'], parent_identity=parent,
                        mechanism=mechanism, probe=probe, until=self.clock() + seconds,
                        opportunities=['explore:' + slot_id])
        return self.ledger.events[-1]

    @staticmethod
    def _identity(record):
        artifact, candidate = record['Artifact'], record['Candidate']
        return dict(kind=artifact['kind'], sha256=artifact['sha256'], entry=candidate['entry'],
                    entry_sha256=candidate['entry_sha256'])

    def _frozen(self, record, *, deadline=None):
        identity = self._identity(record)
        path = stored_path(self.root, record['Candidate']['id'], identity, area='artifacts')
        verify_delivery(path, identity, deadline=deadline)
        return path

    def evaluate(self, workspace, request, *, revision_of=None, execution_id=None, live=False, timeout=float('inf'),
                 salvage=False, workspace_base=None, skip_evaluated=False):
        started = time.monotonic()
        end = started + min(timeout, self._research_budget())
        mode = 'refine' if revision_of else 'initial'
        slot, line, notes = None, None, {}
        try:
            notes = experiment_notes(request) if isinstance(request, dict) else {}
            workspace = Path(workspace).resolve(strict=True)
            source, entry = check_return(workspace, request, live=True)
            line = self.lines[request['line_id']]
            explored = any(row['line'] == line['id'] for row in self.ledger.of('explore'))
            if execution_id and not live or explored:
                turn = next((row for row in self.ledger.of('tool') if row.get('execution_id') == execution_id), None)
                require(turn and execution_id and (turn['status'] == 'ok' or salvage)
                        and turn['workspace'] == str(workspace), 'candidate requires a Host execution in its own workspace')
                require(not salvage or turn['status'] == 'invalid', 'salvage requires an interrupted Host execution')
                if turn['slot_id']:
                    slot = next(row for row in self.ledger.of('explore') if row['id'] == turn['slot_id'])
                    self._slot(slot['id'])
                require(slot['line'] == line['id'] if slot else not explored,
                        'candidate is outside its exploration slot')
            if revision_of:
                require(self.records[revision_of]['Candidate']['line_id'] == line['id'],
                        'refine must preserve the experiment line')
            end = time.monotonic() + self._left(end, slot)
            candidate_id = uuid4().hex
            entry_name = entry.relative_to(source).as_posix() if source.is_dir() else entry.name
            kind = artifact_kind(source)
            with stage_artifact(source, self.root / 'artifacts', entry_name,
                                live_workspace=workspace, deadline=end) as (snapshot, frozen):
                require(artifact_kind(frozen) == kind, 'artifact changed during capture')
                sha = artifact_hash(frozen, deadline=end)
                if line['parent'] is None:
                    require(sha == self.opening['t0_sha256'] and entry_name == self.opening['t0_entry'],
                            'T0 line must use the sealed artifact and entry')
                fp = sha if self.evaluator.fingerprint is artifact_hash else judge_call(
                    lambda: self.evaluator.fingerprint(frozen), self._left(end, slot))
                require(isinstance(fp, str) and fp, 'missing normalized fingerprint')
                for old in self.records.values():
                    if old['Evidence']['invalid'] in ('infrastructure', 'budget'):
                        continue
                    same_turn_update = (skip_evaluated and execution_id and execution_id == old['execution_id']
                                        and sha == old['Artifact']['sha256'])
                    if same_turn_update or (old['Candidate']['line_id'] == line['id'] and old['Artifact']['fingerprint'] == fp):
                        require(old['Candidate']['entry'] == entry_name and old['Artifact']['kind'] == kind,
                                'same fingerprint cannot change artifact type or entry')
                        self._frozen(old, deadline=end)
                        self.ledger.log('reuse', id=old['Candidate']['id'], seconds=time.monotonic() - started, **notes)
                        self._fallback()
                        return old
                require(line['parent'] or not any(row['Candidate']['line_id'] == line['id'] and row['status'] != 'invalid'
                                                  for row in self.records.values()), 'T0 line already frozen')
                artifact = Artifact(kind, sha, fp)
                entry_sha = digest(frozen / entry_name if kind == 'directory' else frozen, deadline=end)
                evidence = request.get('evidence', [])
                predictions = {key: request[key] for key in PREDICTION_FIELDS if request.get(key) is not None}
                archived = freeze_evidence(workspace, [*evidence, *predictions.values()], self.root, candidate_id,
                                           live=True, deadline=end)
                cand = Candidate(candidate_id, line['id'], line['parent'], self.lock.version, entry_sha, entry_name,
                                 archived[:len(evidence)], **dict(zip(predictions, archived[len(evidence):])))
                snapshot.rename(self.root / 'artifacts' / candidate_id)
        except BudgetExpired as exc:
            return self._record(None, None, Evidence(invalid='budget', diagnostic=str(exc)), mode, started,
                                slot=slot, execution_id=execution_id, notes=notes, line=line,
                                workspace_base=workspace_base, salvage=salvage)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            return self._record(None, None, Evidence(invalid='contract', diagnostic=str(exc)), mode, started,
                                slot=slot, execution_id=execution_id, notes=notes, line=line,
                                workspace_base=workspace_base, salvage=salvage)
        return self._judge(cand, artifact, mode, started, end, slot=slot, execution_id=execution_id, notes=notes,
                           workspace_base=workspace_base or (f'sha256:{sha}' if not cand.parent else None), salvage=salvage)

    def remeasure(self, candidate_id, *, if_positive, if_negative):
        started = time.monotonic()
        end = started + self._research_budget()
        old = self.records[candidate_id]
        require(sum(row['id'] == candidate_id for row in self.ledger.of('recheck')) < self.max_remeasurements,
                'candidate reached the re-measurement limit')
        require(old['status'] == 'inconclusive' and old['Candidate']['parent'] and
                if_positive.strip() and if_negative.strip() and if_positive.strip() != if_negative.strip(),
                're-measure requires inconclusive evidence and different actions')
        self.ledger.log('recheck', id=candidate_id, if_positive=if_positive, if_negative=if_negative)
        return self._judge(Candidate(**old['Candidate']), Artifact(**old['Artifact']), 're-measure', started, end)

    def _judge(self, candidate, artifact, mode, started, end, *, slot=None, execution_id=None, notes=None,
               workspace_base=None, salvage=False):
        self.lock.verify()
        parent = self.records.get(candidate.parent)
        record = {'Candidate': asdict(candidate), 'Artifact': asdict(artifact)}
        family = mechanism = None
        try:
            path = self._frozen(record, deadline=end)
            parent_path = self._frozen(parent, deadline=end) if parent else None

            def measure():
                family, mechanism = self.evaluator.classify(path)
                require(family and mechanism, 'artifact needs verifiable family and mechanism')
                if slot:
                    require(mechanism == slot['mechanism'] and self._identity(parent) == slot['parent_identity'],
                            'exploration artifact does not implement the approved probe')
                return family, mechanism, self.evaluator.measure(path, parent_path, candidate.entry, mode)

            family, mechanism, evidence = judge_call(measure, self._left(end, slot))
            self._frozen(record, deadline=end)
            if parent:
                self._frozen(parent, deadline=end)
            evidence = check_evidence(evidence, parent, self.evaluator)
            if not self._left(end, slot):
                raise BudgetExpired('judge exceeded Host or exploration budget')
        except BudgetExpired as exc:
            evidence = Evidence(invalid='budget', diagnostic=str(exc))
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            evidence = Evidence(invalid='infrastructure', diagnostic=str(exc) or type(exc).__name__)
        except (ValueError, TypeError, SyntaxError, LookupError) as exc:
            evidence = Evidence(invalid='eligibility', diagnostic=str(exc))
        self.lock.verify()
        if not self._left(end, slot):
            evidence = Evidence(invalid='budget', diagnostic='judge exceeded Host or exploration budget')
        if slot and not evidence.invalid:
            self.ledger.log('release', slot_id=slot['id'])
        return self._record(candidate, artifact, evidence, mode, started, family, mechanism,
                            slot=slot, execution_id=execution_id, notes=notes, workspace_base=workspace_base, salvage=salvage)

    def _record(self, candidate, artifact, evidence, mode, started, family=None, mechanism=None, *,
                slot=None, execution_id=None, notes=None, line=None, workspace_base=None, salvage=False):
        line = self.lines.get(candidate.line_id) if candidate else line
        parent = self.records.get(candidate.parent) if candidate else None
        measurement = asdict(evidence)
        origin = self.records[candidate.id] if mode == 're-measure' else {}
        if origin:
            history = [row for row in self.ledger.of('evaluate')
                       if row['Candidate'] and row['Candidate']['id'] == candidate.id]
            evidence = conservative_evidence(history, evidence, parent, self.evaluator, self.lock.direction)
            family, mechanism = origin['family'], origin['mechanism']
        status, ruler, gain, pair, attribution = verdict(evidence, parent, line, self.evaluator,
                                                         self.lock.direction, self.min_effect)
        opportunities = list(line['opportunities']) if line else []
        if slot and not evidence.invalid:
            opportunities.extend(slot['opportunities'])
        self.ledger.log('evaluate', Candidate=asdict(candidate) if candidate else None,
                        Artifact=asdict(artifact) if artifact else None, Evidence=asdict(evidence), measurement=measurement,
                        Evaluator={'entry': self.evaluator.entry, 'sha256': dict(self.lock.files)[self.evaluator.entry],
                                   'target_ruler': self.evaluator.target_ruler, 'proxy_ruler': self.evaluator.proxy_ruler,
                                   'source': self.evaluator.source},
                        status=status, mode=mode, ruler=ruler, delta_from_own_parent=gain, paired_deltas=pair, salvage=salvage,
                        parent=line['parent'] if line else None, workspace_base=workspace_base or origin.get('workspace_base'),
                        family=family, mechanism=mechanism, attribution=attribution, opportunities=opportunities,
                        slot_id=slot['id'] if slot else origin.get('slot_id'), execution_id=execution_id or origin.get('execution_id'),
                        seconds=time.monotonic() - started, **(notes if notes is not None else experiment_notes(origin)))
        row = self.ledger.events[-1]
        if candidate:
            self.records[candidate.id] = row
            if parent:
                write_json(self.root / 'CALIBRATION.json', {key: self.ledger.calibration(key, self.records)
                           for key in {r['Candidate']['parent'] for r in self.records.values()} - {None}})
        self._fallback()
        return row

    def _eligible(self, record, ruler):
        if record['Evidence'][ruler] is None or record['status'] == 'invalid':
            return False
        if self.launch_config.require_judge_probe and not any(
            row['candidate_id'] == record['Candidate']['id'] and row['mode'] == 'probe' and row['status'] == 'ok'
            for row in self.ledger.of('judge')
        ):
            return False
        parent = record['Candidate']['parent']
        if not parent:
            return ruler == 'target' or record['Evidence']['target'] is None
        small_exact_gain = ruler == 'target' and record['Evidence']['exact'] and (record['delta_from_own_parent'] or 0) > 0
        return ((record['status'] == 'promising' or small_exact_gain) and record['ruler'] == ruler and
                (ruler == 'target' or self.ledger.calibration(parent, self.records)['status'] == 'calibrated'))

    def promote(self, candidate_id, delivery=None):
        self._phase('sealed')
        self.lock.verify()
        return self._promote(candidate_id, delivery)

    def _promote(self, candidate_id, delivery=None):
        row = self.records[candidate_id]
        require(any(self._eligible(row, ruler) for ruler in ('target', 'proxy')),
                'promotion requires promising target evidence or calibrated proxy evidence')
        frozen = self._frozen(row)
        source = Path(delivery) if delivery is not None else frozen
        identity = self._identity(row)
        verify_delivery(source, identity)
        fp = row['Artifact']['fingerprint']
        require(all(key == candidate_id or item['fingerprint'] != fp for key, item in self.promotions.items()),
                'duplicate normalized artifact fingerprint')
        target = stored_path(self.root, candidate_id, identity)
        if not target.exists():
            with stage_artifact(source, self.root / 'promoted', identity['entry']) as (snapshot, staged):
                verify_delivery(staged, identity)
                snapshot.rename(self.root / 'promoted' / candidate_id)
        try:
            verify_delivery(target, identity)
        except ValueError as exc:
            raise ValueError('promoted artifact changed') from exc
        if candidate_id not in self.promotions:
            self.ledger.log('promote', id=candidate_id, identity=identity, fingerprint=fp)
            self.promotions[candidate_id] = self.ledger.events[-1]
        return target

    def _choices(self):
        choices = []
        for key, row in self.records.items():
            ruler = 'target' if self._eligible(row, 'target') else 'proxy'
            if self._eligible(row, ruler):
                choices.append(dict(ref=key, public_score=row['Evidence'][ruler], ruler=ruler, status='complete',
                                    family=row['family'], fingerprint=row['Artifact']['fingerprint']))
        return choices

    def seal(self, stable, diverse):
        self._phase('sealed')
        self.lock.verify()
        choices = self._choices()
        ruler = 'target' if any(row['ruler'] == 'target' for row in choices) else 'proxy'
        check_portfolio(stable, diverse, choices, self.lock.direction, ruler,
                        distinct_families=self.launch_config.distinct_seat_families)
        for ref in (stable, diverse):
            require(ref in self.promotions, 'both seats need a promotion receipt')
            self._promote(ref)
        self._phase('sealed')
        return self._seal([row for ref in (stable, diverse) for row in choices if row['ref'] == ref],
                          'selection', 'Two approved candidates passed the selection audit.')

    def _fallback(self):
        if self.remaining() or self.ledger.of('final') or self.deadline.phase(self.clock()) == 'sealed':
            return
        return self._seal_best('research_budget_exhausted')

    def closeout(self):
        if finals := self.ledger.of('final'):
            return finals[-1]
        self.lock.verify()
        self._open_closeout()
        return self._seal_best('selection')

    def _seal_best(self, reason):
        selected = []
        failed = set()
        choices = sorted(self._choices(), key=lambda row: (row['ruler'] == 'target',
                         self.lock.direction * row['public_score']), reverse=True)
        distinct = self.launch_config.distinct_seat_families
        for choice in choices:
            if selected and (choice['fingerprint'] == selected[0]['fingerprint'] or
                             distinct and choice['family'] == selected[0]['family']):
                continue
            try:
                self._promote(choice['ref'])
            except (OSError, ValueError):
                failed.add(choice['ref'])
                continue
            selected.append(choice)
            if len(selected) == 2:
                break
        if selected:
            self._open_closeout()
            why = 'Only one eligible, distinct artifact met the selection and promotion requirements.'
            if len(selected) == 2:
                stable, diverse = selected
                check_portfolio(stable['ref'], diverse['ref'], [row for row in choices if row['ref'] not in failed],
                                self.lock.direction, stable['ruler'], distinct_families=distinct)
                why = ('Selected the best eligible score and the highest-ranked distinct family.' if distinct else
                       'Selected the two highest-ranked eligible artifacts with different fingerprints.')
            return self._seal(selected, reason, why)

    def _seal(self, choices, reason, seats_why):
        refs = [row['ref'] for row in choices]
        accounting = self.ledger.selection_accounting(choices[0], self.lock.direction,
                                                      require_probe=self.launch_config.require_judge_probe)
        probed = {row['candidate_id'] for row in self.ledger.of('judge') if row['mode'] == 'probe' and row['status'] == 'ok'}
        self.ledger.log('final', refs=refs, ruler=choices[0]['ruler'], reason=reason, seats_why=seats_why, lock=self.lock.version,
                        seat_acceptance={ref: dict(probe_ok=ref in probed, delivery_ready=False) for ref in refs},
                        seat_rulers={row['ref']: row['ruler'] for row in choices},
                        seats={ref: self.promotions[ref]['identity'] for ref in refs}, **accounting)
        receipt = self.ledger.events[-1]
        write_json(self.root / 'FINAL_SELECTION_RECEIPT.json', receipt)
        self.ops.finish_round()
        return receipt

    def judge(self, candidate_id, adapter, *, timeout, peer_final=None, reveal_at=None):
        """Run sealed judge code, with scores released only after both final receipts."""
        started = time.monotonic()
        require(adapter.lock == self.lock and isfinite(timeout) and timeout > 0, 'judge needs the Host lock and time limit')
        self.lock.verify()
        record = self.records[candidate_id]
        identity = self._identity(record)
        require(record['status'] != 'invalid', 'judge requires a verified frozen candidate')
        mode, diagnostic = 'probe', None
        if peer_final is None and reveal_at is None:
            end = started + min(timeout, self._research_budget())
            path = stored_path(self.root, candidate_id, identity, area='artifacts')
        else:
            finals = self.ledger.of('final')
            require(finals and candidate_id in finals[-1]['seats'] and peer_final and
                    reveal_at is not None and isfinite(reveal_at) and self.clock() >= reveal_at,
                    'sealed judge scores are still under embargo')
            peer = json.loads(Path(peer_final).read_bytes())
            require(peer.get('kind') == 'final' and peer.get('lock') == self.lock.version and peer.get('seats') and
                    set(peer['seats']).isdisjoint(finals[-1]['seats']), 'judge requires the other arm’s final receipt')
            mode, end = 'final', started + timeout
            path = stored_path(self.root, candidate_id, identity)
            require(finals[-1]['seats'][candidate_id] == identity, 'judge candidate differs from the sealed seat')
        try:
            verify_delivery(path, identity, deadline=end)
            receipt = judge_call(lambda: adapter.run(path, identity, mode, self.root),
                                 self._left(end) if mode == 'probe' else end - time.monotonic())
            verify_delivery(path, identity, deadline=end)
            require(receipt['source'] == 'sealed-judge' and receipt['verified'] is True and receipt['lock'] == self.lock.version and
                    receipt['entry'] == self.lock.entry and receipt['identity'] == identity and
                    receipt['mode'] == mode and (isfinite(receipt['score']) if mode == 'final' else 'score' not in receipt),
                    'judge receipt does not match the frozen candidate and release mode')
            if mode == 'probe' and not self._left(end):
                raise BudgetExpired('judge probe exceeded Host budget')
            status, reason = 'ok', None
        except (RuntimeError, OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
            receipt = None
            status, reason = 'invalid', 'budget' if isinstance(exc, BudgetExpired) else 'judge'
            diagnostic = str(exc)
        self.ledger.log('judge', candidate_id=candidate_id, mode=mode, status=status, reason=reason,
                        identity=identity, receipt=receipt, seconds=time.monotonic() - started, diagnostic=diagnostic,
                        probe_ok=mode == 'probe' and status == 'ok',
                        delivery_ready=mode == 'final' and status == 'ok' and receipt.get('delivery_valid') is True)
        row = self.ledger.events[-1]
        self._fallback()
        return row
