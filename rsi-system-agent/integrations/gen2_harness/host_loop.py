"""Trusted single-run Host. Researchers choose their own order of work."""
from dataclasses import asdict, replace
import json
from math import isfinite
from pathlib import Path
import subprocess
import tempfile
import time
from uuid import uuid4

from .contracts import Artifact, Candidate, Evidence, artifact_hash, check_return, copy_artifact, digest, freeze_evidence
from .gates import check_portfolio, check_split, require
from .ledger import Ledger, write_json


class Host:
    def __init__(self, root, lock, evaluator, split, deadline, *, error_ids, research_refs,
                 min_effect, budget_seconds, clock=time.time, split_options=None):
        require(evaluator.entry == lock.entry and min_effect > 0 and budget_seconds > 0 and
                all(isfinite(x) for x in (min_effect, budget_seconds)), 'invalid Host ruler or budget')
        lock.verify()
        self.root, self.lock, self.evaluator, self.deadline = Path(root).resolve(), lock, evaluator, deadline
        self.error_ids, self.research_refs = frozenset(error_ids), dict(research_refs)
        self.min_effect, self.budget, self.clock = min_effect, budget_seconds, clock
        self.ledger = Ledger(self.root)
        binding = dict(lock=lock.version, deadline=asdict(deadline), effect=min_effect, budget=budget_seconds,
                       errors=sorted(self.error_ids), research=dict(self.research_refs),
                       rulers=[evaluator.target_ruler, evaluator.proxy_ruler],
                       split=[str(Path(view).resolve()) for view in split])
        starts = self.ledger.of('start')
        if starts:
            require(starts[0]['binding'] == binding, 'cannot change a started run’s ruler, budget or inputs')
            self.split_report = starts[0]['split']
        else:
            self.split_report = check_split(*split, **(split_options or {}))
            self.ledger.log('start', binding=binding, split=self.split_report)
        self.lines = {row['id']: row for row in self.ledger.of('line')}
        self.research_refs.update({ref['id']: ref['error_id'] for row in self.lines.values() for ref in row['refs']})
        self.records = {row['Candidate']['id']: row for row in self.ledger.of('evaluate') if row['Candidate']}
        self.promotions = {row['id']: row for row in self.ledger.of('promote')}
        if final := self.ledger.of('final'):
            write_json(self.root / 'FINAL_SELECTION_RECEIPT.json', final[-1])
        for name in ('artifacts', 'promoted'):
            (self.root / name).mkdir(exist_ok=True)

    def _phase(self, expected):
        require(not self.ledger.of('final') and self.deadline.phase(self.clock()) == expected,
                f'operation requires {expected} window')
        if expected == 'research':
            require(not self.ledger.of('seal_window'), 'research is closed')
        elif not self.ledger.of('seal_window'):
            self.active_exploration()
            self.ledger.log('seal_window')

    def remaining(self):
        spent = sum(row['seconds'] for row in self.ledger.of('evaluate') + self.ledger.of('tool'))
        return max(0, min(self.deadline.freeze_at - self.clock(), self.budget - spent))

    def launch(self, executor, role, config):
        self._phase('research')
        allowed = min(role.timeout, self.remaining())
        require(allowed > 0, 'research budget exhausted')
        protected = (self.root, self.lock.path.parent)
        self.lock.verify()
        return self._execute(lambda: executor.isolated_launch(replace(role, timeout=allowed),
                             replace(config, forbidden=(*config.forbidden, *protected))))

    def resume(self, executor, session_id, prompt):
        self._phase('research')
        require(self.remaining() > 0, 'research budget exhausted')
        self.lock.verify()
        return self._execute(lambda: executor.resume(session_id, prompt, timeout=self.remaining()))

    def _execute(self, run):
        started = time.monotonic()
        try:
            receipt = run()
        except (OSError, ValueError, subprocess.SubprocessError):
            self.ledger.log('tool', status='invalid', seconds=time.monotonic() - started)
            raise
        self.ledger.log('tool', status=receipt['status'], seconds=time.monotonic() - started,
                        transcript=receipt.get('transcript'))
        return receipt

    def line(self, id, *, parent=None, error_id=None, origin='internal', source=None, ablation=False, refs=()):
        self._phase('research')
        require(id not in self.lines and (parent is None and not self.lines or
                parent in self.records and self.records[parent]['status'] != 'invalid'), 'line requires its verified parent')
        require(parent is None or error_id in self.error_ids, 'line must address a measured residual')
        require(origin in {'public', 'internal'} and (origin != 'public' or source and not ablation) and
                (not ablation or parent is not None), 'invalid provenance or ablation control')
        for ref in refs:
            require(not set(ref) - {'id', 'error_id', 'source'} and ref.get('id') and ref.get('error_id') == error_id
                    and (self.research_refs.get(ref['id']) == error_id or
                         (ref['id'] not in self.research_refs and ref.get('source'))),
                    'research reference does not address the line’s error')
        self.ledger.log('line', id=id, parent=parent, error_id=error_id, origin=origin, source=source,
                        ablation=ablation, refs=list(refs), opportunities=['research:' + ref['id'] for ref in refs])
        self.lines[id] = self.ledger.events[-1]
        self.research_refs.update({ref['id']: error_id for ref in refs})

    def active_exploration(self):
        history = [row for row in self.ledger.events if row['kind'] in {'explore', 'release'}]
        if not history or history[-1]['kind'] == 'release':
            return None
        slot = history[-1]
        if self.clock() >= slot['until'] or self.remaining() < slot['probe_seconds']:
            self.ledger.log('release', line=slot['line'])
            return None
        return slot

    def explore(self, line_id, mechanism, probe, *, seconds):
        self._phase('research')
        require(self.active_exploration() is None, 'exploration slot is in use')
        line = self.lines[line_id]
        require(line['parent'] and mechanism.strip() and probe.strip() and 0 < seconds <= self.remaining(),
                'exploration needs a parent, different mechanism and affordable probe')
        ancestor = line['parent']
        while ancestor:
            rec = self.records[ancestor]
            require(rec['mechanism'] != mechanism, 'exploration repeats an ancestor mechanism')
            ancestor = rec['Candidate']['parent']
        require(not any(row['parent'] == line['parent'] and row['mechanism'] == mechanism
                        for row in self.ledger.of('explore')), 'exploration repeats a probe from the same parent')
        self.ledger.log('explore', line=line_id, parent=line['parent'], mechanism=mechanism, probe=probe,
                        probe_seconds=seconds, until=self.clock() + seconds, opportunities=['explore:' + line_id])
        return self.ledger.events[-1]

    def _frozen(self, record):
        path = self.root / 'artifacts' / record['Candidate']['id']
        require(artifact_hash(path) == record['Artifact']['sha256'], 'verified artifact changed')
        return path

    def evaluate(self, workspace, request, *, revision_of=None):
        self._phase('research')
        require(self.remaining() > 0, 'research budget exhausted')
        started = time.monotonic()
        mode = 'refine' if revision_of else 'initial'
        try:
            workspace = Path(workspace).resolve(strict=True)
            source, entry = check_return(workspace, request)
            line = self.lines.get(request['line_id'])
            require(line is not None, 'unknown Host line')
            if line['parent'] is None:
                require(not any(row['Candidate']['line_id'] == line['id'] and row['status'] != 'invalid'
                                for row in self.records.values()), 'T0 line already frozen')
            if revision_of:
                prev = self.records[revision_of]
                require(prev['Candidate']['line_id'] == line['id'], 'refine must preserve the experiment line')
            candidate_id = uuid4().hex
            frozen = self.root / 'artifacts' / candidate_id
            copy_artifact(source, frozen)
            artifact = Artifact(artifact_hash(frozen), self.evaluator.fingerprint(frozen))
            require(isinstance(artifact.fingerprint, str) and artifact.fingerprint, 'missing normalized fingerprint')
            if revision_of:
                require(artifact.fingerprint != prev['Artifact']['fingerprint'], 'same artifact requires re-measurement')
            entry_name = entry.relative_to(source).as_posix() if source.is_dir() else ''
            cand = Candidate(candidate_id, line['id'], line['parent'], self.lock.version, digest(frozen / entry_name),
                             entry_name, freeze_evidence(workspace, request.get('evidence'), self.root, candidate_id))
        except (KeyError, OSError, TypeError, ValueError) as exc:
            return self._record(None, None, Evidence(invalid='contract', diagnostic=str(exc)), mode, started)
        return self._judge(cand, artifact, mode, started)

    def remeasure(self, candidate_id, *, if_positive, if_negative):
        self._phase('research')
        old = self.records[candidate_id]
        require(old['status'] == 'inconclusive' and old['Candidate']['parent'] and self.remaining() > 0 and
                if_positive.strip() and if_negative.strip() and if_positive.strip() != if_negative.strip(),
                're-measure requires inconclusive evidence and different actions')
        self.ledger.log('recheck', id=candidate_id, if_positive=if_positive, if_negative=if_negative)
        return self._judge(Candidate(**old['Candidate']), Artifact(**old['Artifact']), 're-measure', time.monotonic())

    def _judge(self, candidate, artifact, mode, started):
        self.lock.verify()
        line = self.lines[candidate.line_id]
        path = self.root / 'artifacts' / candidate.id
        parent = self.records.get(candidate.parent)
        family = mechanism = None
        try:
            require(artifact_hash(path) == artifact.sha256, 'artifact changed before validation')
            family, mechanism = self.evaluator.classify(path)
            require(family and mechanism, 'artifact needs verifiable family and mechanism')
            slots = [slot for slot in self.ledger.of('explore') if slot['line'] == line['id']]
            if slots:
                require(mechanism == slots[-1]['mechanism'] and parent['mechanism'] != mechanism,
                        'exploration artifact does not implement the claimed mechanism')
            evidence = self.evaluator.measure(path, self._frozen(parent) if parent else None, candidate.entry, mode)
            require(artifact_hash(path) == artifact.sha256, 'artifact changed during validation')
            if parent:
                self._frozen(parent)
            require(isinstance(evidence, Evidence) and all(isfinite(s) for s in (evidence.target, evidence.proxy)
                    if s is not None) and (evidence.invalid or evidence.target is not None or evidence.proxy is not None),
                    'evaluator returned invalid evidence')
            if evidence.invalid:
                evidence = Evidence(invalid=evidence.invalid, diagnostic=evidence.diagnostic)
            if evidence.interval is not None:
                low, high = evidence.interval
                require(isfinite(low) and isfinite(high) and low <= high, 'invalid paired interval')
            self._phase('research')
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            evidence = Evidence(invalid='infrastructure', diagnostic=type(exc).__name__)
        except (ValueError, TypeError, SyntaxError, LookupError) as exc:
            evidence = Evidence(invalid='eligibility', diagnostic=str(exc))
        self.lock.verify()
        if slot := self.active_exploration():
            if slot['line'] == line['id'] and not evidence.invalid:
                self.ledger.log('release', line=line['id'])
        return self._record(candidate, artifact, evidence, mode, started, family, mechanism)

    def _record(self, candidate, artifact, evidence, mode, started, family=None, mechanism=None):
        status, ruler, gain, pair, attribution = 'invalid', None, None, None, None
        line = self.lines.get(candidate.line_id) if candidate else None
        parent = self.records.get(candidate.parent) if candidate else None
        if not evidence.invalid:
            status = 'inconclusive'
            if parent:
                scores = {key: self.lock.direction * (value - parent['Evidence'][key])
                          for key, value in (('target', evidence.target), ('proxy', evidence.proxy))
                          if value is not None and parent['Evidence'][key] is not None}
                ruler = next(iter(scores), None)
                gain = scores.get(ruler)
                if len(scores) == 2:
                    pair = (scores['proxy'], scores['target'])
                if gain is not None and (evidence.interval or evidence.exact):
                    low, high = evidence.interval or (gain, gain)
                    status = 'promising' if low >= self.min_effect else 'refuted' if high < self.min_effect else status
                if ruler == 'target' and line['origin'] == 'public':
                    attribution = {'public_absorption_delta': gain, 'source': line['source']}
                if ruler == 'target' and line['ablation']:
                    attribution = {'internal_ablation_delta': gain, 'matched_parent_sha256': parent['Artifact']['sha256']}
        opportunities = list(line['opportunities']) if line else []
        if line and any(slot['line'] == line['id'] and slot['mechanism'] == mechanism for slot in self.ledger.of('explore')):
            opportunities.append('explore:' + line['id'])
        self.ledger.log('evaluate', Candidate=asdict(candidate) if candidate else None,
                        Artifact=asdict(artifact) if artifact else None, Evidence=asdict(evidence),
                        Evaluator={'entry': self.evaluator.entry, 'sha256': dict(self.lock.files)[self.evaluator.entry],
                                   'target_ruler': self.evaluator.target_ruler, 'proxy_ruler': self.evaluator.proxy_ruler},
                        status=status, mode=mode, ruler=ruler, delta_from_own_parent=gain, paired_deltas=pair,
                        family=family, mechanism=mechanism, attribution=attribution, opportunities=opportunities,
                        seconds=time.monotonic() - started)
        row = self.ledger.events[-1]
        if candidate:
            self.records[candidate.id] = row
            if parent:
                write_json(self.root / 'CALIBRATION.json', {key: self.ledger.calibration(key, self.records)
                           for key in {r['Candidate']['parent'] for r in self.records.values()} - {None}})
        return row

    def _eligible(self, record, ruler):
        if record['Evidence'][ruler] is None or record['status'] == 'invalid':
            return False
        parent = record['Candidate']['parent']
        if not parent:
            return ruler == 'target'
        return (record['status'] == 'promising' and record['ruler'] == ruler and
                (ruler == 'target' or self.ledger.calibration(parent, self.records)['status'] == 'calibrated'))

    def promote(self, candidate_id, delivery=None):
        self._phase('sealed')
        self.lock.verify()
        row = self.records[candidate_id]
        require(any(self._eligible(row, ruler) for ruler in ('target', 'proxy')),
                'promotion requires promising target evidence or calibrated proxy evidence')
        frozen = self._frozen(row)
        source = Path(delivery) if delivery is not None else frozen
        expected, fp = row['Artifact']['sha256'], row['Artifact']['fingerprint']
        require(artifact_hash(source) == expected, 'validated and delivery SHA-256 differ')
        require(all(key == candidate_id or item['fingerprint'] != fp for key, item in self.promotions.items()),
                'duplicate normalized artifact fingerprint')
        target = self.root / 'promoted' / candidate_id
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=target.parent) as staging:
                snapshot = Path(staging) / 'artifact'
                copy_artifact(source, snapshot)
                require(artifact_hash(snapshot) == expected, 'delivery changed during promotion')
                self._phase('sealed')
                snapshot.rename(target)
        require(artifact_hash(target) == expected, 'promoted artifact changed')
        if candidate_id not in self.promotions:
            self.ledger.log('promote', id=candidate_id, sha256=expected, fingerprint=fp)
            self.promotions[candidate_id] = self.ledger.events[-1]
        return target

    def seal(self, stable, diverse):
        self._phase('sealed')
        self.lock.verify()
        ruler = 'target' if any(self._eligible(row, 'target') for row in self.records.values()) else 'proxy'
        choices = []
        for key, row in self.records.items():
            picked = 'target' if self._eligible(row, 'target') else 'proxy'
            if self._eligible(row, picked):
                choices.append(dict(ref=key, public_score=row['Evidence'][picked], ruler=picked, status='complete',
                                    family=row['family'], fingerprint=row['Artifact']['fingerprint']))
        check_portfolio(stable, diverse, choices, self.lock.direction, ruler)
        for ref in (stable, diverse):
            require(ref in self.promotions, 'both seats need a promotion receipt')
            self.promote(ref)
        self._phase('sealed')
        self.ledger.log('final', refs=[stable, diverse], ruler=ruler,
                        seat_rulers={row['ref']: row['ruler'] for row in choices if row['ref'] in (stable, diverse)},
                        seats={ref: self.promotions[ref]['sha256'] for ref in (stable, diverse)})
        receipt = self.ledger.events[-1]
        write_json(self.root / 'FINAL_SELECTION_RECEIPT.json', receipt)
        return receipt
