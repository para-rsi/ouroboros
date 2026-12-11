import importlib.util
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('m0_runner',ROOT/'control/baseline-completion-20261026/runner.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


class M0RunnerTests(unittest.TestCase):
    def test_unadmitted_task_does_not_start_a_clock(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            ws=folder/'ws';ws.mkdir()
            (folder/'WORKSPACES.json').write_text(json.dumps([{'task':'umud','workspace':str(ws)}]))
            with patch.object(runner,'HERE',folder), patch.object(runner,'validate_m0',return_value={}), patch.object(runner,'check_launch',side_effect=ValueError('held')):
                with self.assertRaisesRegex(ValueError,'held'):runner.run('umud')
            self.assertFalse((folder/'jobs/umud/CLOCK.json').exists())

    def test_existing_clock_is_not_renewed(self):
        with tempfile.TemporaryDirectory() as d:
            spec={'research_seconds':43200,'total_seconds':46800,'score_wait_seconds':86400}
            first=runner.ensure_clock(Path(d),spec)
            with patch.object(runner.time,'time',return_value=first['started_epoch']+100):
                self.assertEqual(runner.ensure_clock(Path(d),spec),first)

    def test_unknown_submission_write_is_reconciled_without_repeating(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);(folder/'SUBMISSION_INTENT.json').write_text('{}')
            row=SimpleNamespace(ref=123,status='COMPLETE',public_score='0.2',error_description='',
                                description='m0p002-20261027 umud fresh baseline')
            class API:
                def competition_submissions(self,*args,**kwargs):return [row]
                def competition_submit(self,*args,**kwargs):raise AssertionError('do not repeat unknown writes')
            spec={'task':'umud','competition':'umud','prior_score':0.3,'prior_ref':122,'direction':'lower'}
            with patch.object(runner,'host_kaggle_api',return_value=API()):
                runner.publish(spec,folder,folder/'unused.csv',{'score_deadline_epoch':time.time()+30},lambda *a,**k:None)
            self.assertEqual(json.loads((folder/'RESULT.json').read_text())['decision'],'new_observed_best')

    def test_private_history_spec_is_rejected_before_research(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);(folder/'admission').mkdir();ws=folder/'ws';ws.mkdir()
            (folder/'admission/umud.json').write_text(json.dumps({'status':'passed','workspace':str(ws)}))
            with patch.object(runner,'HERE',folder),patch.object(runner,'validate_m0',return_value={}),patch.object(runner,'check_launch'):
                with self.assertRaisesRegex(ValueError,'fresh admitted'):
                    runner.preflight({'task':'umud','workspace':str(ws),'historical_artifacts':'old','baseline_mode':'fixed-p-empty-m-v1'})
