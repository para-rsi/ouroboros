"""Native Agent artifact views; formal submissions remain controller-owned."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import shutil
from datetime import datetime, timezone


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        stream.write(text); stream.flush(); os.fsync(stream.fileno())
        temporary = stream.name
    os.replace(temporary, path)


class RunArtifacts:
    def __init__(self, work, task, versions, native_log=".engine/claude.jsonl"):
        self.work, self.task, self.versions = Path(work), task, versions
        self.native_log = native_log
        self.status, self.candidate = 'running', None
        self.key = os.environ.get('KAGGLE_AUTO_API_KEY', '')
        previous = self.work / 'manifest.json'
        prior = json.loads(previous.read_text()) if previous.exists() else {}
        self.interrupted = prior.get('trace', {}).get('interrupted_previous_attempt', False) or (
            os.environ.get('KAGGLE_AUTO_RESUME') == '1' and prior.get('status') != 'completed')
        self.identity = {k:task.get(k) for k in ('commit_id','run_id')}
        self.identity['competition'] = task.get('kaggle_url', '').rstrip('/').rsplit('/', 1)[-1] or None
        for name in ('trace', 'experiments', 'submission'):
            (self.work / name).mkdir(exist_ok=True)
        self.repair_tail()
        self.event('engine.started', {'resume':os.environ.get('KAGGLE_AUTO_RESUME') == '1'})
        self.write('ARTIFACTS.json', {'schema_version':1, 'logs':['trace/events.jsonl', self.native_log, '.engine/skill-events.jsonl'],
                                   'experiments':['EXPERIMENTS.jsonl'], 'files':['manifest.json','summary.md','submission/manifest.json'],
                                   'checkpoints':['.engine/checkpoint.json']})
        self.refresh()

    def repair_tail(self):
        path = self.work / 'trace/events.jsonl'
        if not path.exists() or not path.stat().st_size:
            return
        with path.open('r+b') as stream:
            stream.seek(-1, 2)
            if stream.read(1) == b'\n':
                return
            self.interrupted = True
            position = stream.tell()
            boundary = 0
            while position:
                start = max(0, position - 65536)
                stream.seek(start); block = stream.read(position - start)
                if b'\n' in block:
                    boundary = start + block.rfind(b'\n') + 1
                    break
                position = start
            stream.seek(boundary)
            with (self.work / 'trace/interrupted-tail.log').open('ab') as archive:
                shutil.copyfileobj(stream, archive)
                archive.flush(); os.fsync(archive.fileno())
            stream.truncate(boundary); stream.flush(); os.fsync(stream.fileno())

    def clean(self, value):
        if isinstance(value, dict):
            return {k:'[REDACTED]' if k.lower() in {'api_key','authorization','password','access_token'} else self.clean(v)
                    for k,v in value.items()}
        if isinstance(value, list):
            return [self.clean(v) for v in value]
        if isinstance(value, str) and self.key:
            for key in {self.key, json.dumps(self.key)[1:-1]}:
                value = value.replace(key, '[REDACTED]')
        return value

    def write(self, name, value):
        atomic_text(self.work / name, json.dumps(self.clean(value), ensure_ascii=False, allow_nan=False, indent=2))

    def record_plan(self, checkpoint, report, candidate, origin='researcher_return'):
        """Keep intended work separate from later reports and observed status."""
        identity=(candidate or {}).get('storage_path') or (candidate or {}).get('path') or (candidate or {}).get('operation_id')
        marker={'candidate':identity,'next_plan':report.get('next_plan'),'plan_outcome':report.get('plan_outcome'),
                'status':report.get('status'),'reason':report.get('reason'),'origin':origin}
        if checkpoint.get('last_plan_report')==marker:return
        checkpoint['last_plan_report']=marker
        revision=checkpoint.get('plan_revision',0)+1
        while (self.work/f'.engine/plan-returns/{revision}.json').exists():revision+=1
        checkpoint['plan_revision']=revision
        snapshot=f'.engine/plan-returns/{revision}.json'
        self.write(snapshot,{'origin':origin,'report':report,'candidate':candidate,
                            'native_invocation':checkpoint.get('native_invocations')})
        previous=checkpoint.get('candidate_plan')
        if previous:
            self.event('candidate.followup',{'candidate_id':previous['candidate_id'],
                'planned_next':previous.get('next_plan'),'researcher_reported_outcome':report.get('plan_outcome'),
                'outcome_status':'reported' if report.get('plan_outcome') else 'not_reported',
                'observed_status':report.get('status'),'observed_candidate':candidate,
                'reason':report.get('reason'),'origin':origin,'snapshot':snapshot,'native_records':self.native_log})
        if candidate and (not previous or previous['candidate_id']!=identity or
                ('next_plan' in report and previous.get('next_plan')!=report.get('next_plan'))):
            value={'candidate_id':identity,'next_plan':report.get('next_plan'),
                'plan_status':'recorded' if report.get('next_plan') else 'not_recorded','snapshot':snapshot}
            checkpoint['candidate_plan']=value;self.event('candidate.plan',value)

    def event(self, kind, data):
        value = {'schema_version':1, **self.identity, 'timestamp':datetime.now(timezone.utc).isoformat(),
                 'kind':kind, 'source':'rsi-agent', 'data':self.clean(data)}
        value['event_id'] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        with (self.work / 'trace/events.jsonl').open('a') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n'); stream.flush(); os.fsync(stream.fileno())

    def refresh(self, status=None, candidate=None):
        if status:
            self.status = status
        if candidate is not None:
            self.candidate = candidate
        experiments, issues = {}, []
        source = self.work / 'EXPERIMENTS.jsonl'
        if source.is_symlink():
            issues.append('unsafe_experiment_source')
        elif source.exists():
            for line in source.read_text().splitlines():
                try:
                    row = self.clean(json.loads(line))
                    if type(row.get('schema_version', 1)) is not int or row.get('schema_version', 1) != 1:
                        raise ValueError('Unsupported experiment schema')
                    if not isinstance(row.get('experiment_id'), str) or not row['experiment_id']:
                        raise ValueError('Missing experiment identity')
                    if row.get('status') not in {'planned','running','completed','failed','interrupted'}:
                        raise ValueError('Invalid experiment status')
                    json.dumps(row, allow_nan=False)
                    row.update(schema_version=1, source='EXPERIMENTS.jsonl', evidence='EXPERIMENTS.jsonl')
                    experiments[row['experiment_id']] = row
                except (ValueError, TypeError, AttributeError):
                    issues.append('invalid_experiment_record')
        atomic_text(self.work / 'experiments/index.jsonl', ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in experiments.values()))
        coverage = 'structured' if experiments else ('notes_only' if (self.work / 'RUN_STATUS.md').exists() else 'not_reported')
        candidate = self.candidate
        if candidate and candidate.get('type', 'file') == 'file':
            path = self.work / candidate['path']
            candidate = {**candidate, 'storage_path':candidate['path'], 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        self.write('submission/manifest.json', {'schema_version':1, 'candidate':candidate,
                                              'submission_id':None, 'state':'controller_owned'})
        self.write('manifest.json', {'schema_version':1, **self.identity, 'kaggle_url':self.task.get('kaggle_url'),
                   'engine':{'name':'rsi-agent'}, 'versions':self.versions, 'status':self.status,
                   'budget':self.task['budget'], 'deadline_at':self.task['deadline_at'],
                   'paths':{'trace':'trace/events.jsonl','experiments':'experiments/index.jsonl',
                            'submission':'submission/manifest.json','checkpoints':'.engine/checkpoint.json',
                            'native_trace':self.native_log,'summary':'summary.md','workspace':'.'},
                   'trace':{'state':'live' if self.status == 'running' else ('incomplete' if self.status != 'completed' or issues or self.interrupted else 'captured'),
                            'interrupted_previous_attempt':self.interrupted,
                            'scope':'emitted native session events; original log and skill events retained', 'issues':issues},
                   'experiment_count':len(experiments), 'experiment_coverage':coverage})
        atomic_text(self.work / 'summary.md', f'# Run {self.identity["run_id"]}\n\nStatus: {self.status}\n\nExperiments: {len(experiments)} ({coverage})\n\nSee RESULT.md / RUN_STATUS.md for reported conclusions and next steps. Formal submission receipt belongs to the controller.\n')
