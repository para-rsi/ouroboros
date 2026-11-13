import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi_agent.artifacts import RunArtifacts


class ArtifactsTest(unittest.TestCase):
    def test_plan_and_actual_return_are_preserved_as_separate_snapshots(self):
        with tempfile.TemporaryDirectory() as temporary:
            work=Path(temporary);tracker=RunArtifacts(work,{'run_id':'fixture','commit_id':'fixture','budget':{},'deadline_at':'original'}, {})
            checkpoint={'native_invocations':1};candidate={'path':'.engine/candidates/existing.csv','validation':{'fixture':True}}
            tracker.record_plan(checkpoint,{'status':'running','next_plan':'Measure the alternative'},candidate)
            actual={'what_happened':'Measured and rejected','evidence_refs':['experiment.json'],'decision_changed':'Keep baseline'}
            tracker.record_plan(checkpoint,{'status':'running','plan_outcome':actual},candidate)
            tracker.record_plan(checkpoint,{'status':'running','plan_outcome':actual},candidate)
            rows=[json.loads(line) for line in (work/'trace/events.jsonl').read_text().splitlines()]
            pairs=[row['data'] for row in rows if row['kind']=='candidate.followup']
            self.assertEqual(len(pairs),1);self.assertEqual(pairs[0]['planned_next'],'Measure the alternative')
            self.assertEqual(pairs[0]['researcher_reported_outcome'],actual)
            self.assertTrue((work/pairs[0]['snapshot']).is_file())
            self.assertEqual(checkpoint['candidate_plan']['candidate_id'],candidate['path'])

    def test_revisions_failures_redaction_and_interruption(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {'KAGGLE_AUTO_API_KEY':'test-secret','KAGGLE_AUTO_RESUME':'0'}):
            work = Path(temporary)
            task = {'commit_id':'批次', 'run_id':'run', 'budget':{'seconds':1}, 'deadline_at':'original'}
            tracker = RunArtifacts(work, task, {})
            source = work / 'EXPERIMENTS.jsonl'
            source.write_text('{"experiment_id":"e1","status":"running"}\n{"experiment_id":"e1","status":"failed","decision":"test-secret"}\n{"broken":')
            tracker.refresh('interrupted')
            rows = [json.loads(line) for line in (work / 'experiments/index.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['status'], 'failed')
            self.assertEqual(rows[0]['decision'], '[REDACTED]')
            self.assertEqual(json.loads((work / 'manifest.json').read_text())['trace']['state'], 'incomplete')
            os.environ['KAGGLE_AUTO_RESUME'] = '1'
            resumed = RunArtifacts(work, task, {})
            source.write_text('{"experiment_id":"e1","status":"failed"}\n')
            resumed.refresh('completed')
            self.assertTrue(json.loads((work / 'manifest.json').read_text())['trace']['interrupted_previous_attempt'])

    def test_torn_trace_is_archived_before_resuming(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {'KAGGLE_AUTO_RESUME':'0'}):
            work = Path(temporary)
            task = {'run_id':'run', 'commit_id':'batch', 'budget':{}, 'deadline_at':'original'}
            RunArtifacts(work, task, {})
            trace = work / 'trace/events.jsonl'
            with trace.open('a') as stream:
                stream.write('{"unfinished":')
            tracker = RunArtifacts(work, task, {})
            tracker.refresh('completed')
            self.assertEqual(len([json.loads(line) for line in trace.read_text().splitlines()]), 2)
            self.assertEqual((work / 'trace/interrupted-tail.log').read_text(), '{"unfinished":')
            self.assertEqual(json.loads((work / 'manifest.json').read_text())['trace']['state'], 'incomplete')
