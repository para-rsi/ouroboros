import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi_agent.artifacts import RunArtifacts


class ArtifactsTest(unittest.TestCase):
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
