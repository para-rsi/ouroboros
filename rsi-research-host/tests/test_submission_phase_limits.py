import importlib.util
from pathlib import Path
import sys,tempfile,time,unittest
from unittest.mock import patch,Mock
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'control/baseline-completion-20261026'))
import runner

class PhaseLimitTests(unittest.TestCase):
 def test_expired_mid_write_window_only_reconciles_receipts(self):
  with tempfile.TemporaryDirectory() as d:
   folder=Path(d);api=Mock();clock={'submit_deadline_epoch':time.time()-1,'score_deadline_epoch':time.time()+3600}
   with patch.object(runner,'authenticate',return_value=api),patch.object(runner,'collect_score') as collect:
    runner.publish({'task':'unit-mid','competition':'test','submission_description':'E12 unit mid'},folder,folder/'file.csv',clock,lambda *a,**k:None)
   api.competition_submit.assert_not_called();collect.assert_called_once()
 def test_unique_phase_description_is_used_for_write_and_receipt(self):
  with tempfile.TemporaryDirectory() as d:
   folder=Path(d);csv=folder/'file.csv';csv.write_text('id,prediction\n1,0\n');api=Mock()
   clock={'score_deadline_epoch':time.time()+60}
   with patch.object(runner,'authenticate',return_value=api),patch.object(runner,'quota_available',return_value=(True,{})),patch.object(runner,'collect_score'):
    runner.publish({'task':'unit-mid','competition':'test','submission_description':'E12 unit mid'},folder,csv,clock,lambda *a,**k:None)
   self.assertEqual(api.competition_submit.call_args.args[1],'E12 unit mid')
   with patch.object(runner,'authenticate',return_value=api),patch.object(runner,'collect_score'):
    runner.publish({'task':'unit-mid','competition':'test','submission_description':'E12 unit mid'},folder,csv,clock,lambda *a,**k:None)
   self.assertEqual(api.competition_submit.call_count,1)
