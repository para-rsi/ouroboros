import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rsi_ml.candidate_evaluation import save_candidate


class SavedCandidateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)/'workspace'; self.work.mkdir()
        (self.work/'dev.csv').write_text('existing development predictions')
        (self.work/'package').mkdir()
        (self.work/'package/submission.csv').write_text('existing test predictions')
        self.request = {'workspace':str(self.work), 'task_id':'line-1',
                        'candidate':'dev.csv', 'delivery_path':'package',
                        'next_plan':{'question':'What would change the next choice?'}}

    def test_registers_directory_without_claiming_qualification_or_running_inference(self):
        saved = save_candidate(self.request)
        self.assertEqual(saved['action'], 'checkpoint')
        self.assertEqual(saved['evaluation'], {'config':None, 'results':None})
        self.assertEqual(saved['candidate']['delivery_path'], str(self.work/'package'))
        self.assertNotIn('delivery_validation', saved)
        checkpoint = json.loads((self.work/'CANDIDATE_CHECKPOINT.json').read_text())
        self.assertEqual(checkpoint, json.loads((self.work/'RETURN.json').read_text()))
        # An interrupted later report cannot erase the last explicit checkpoint.
        (self.work/'RETURN.json').write_text('{"partial":')
        self.assertEqual(json.loads((self.work/'CANDIDATE_CHECKPOINT.json').read_text()), saved)

    def test_missing_and_foreign_artifacts_are_not_registered(self):
        for value in ('missing', '../outside'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                save_candidate({**self.request, 'candidate':value})
        self.assertFalse((self.work/'CANDIDATE_CHECKPOINT.json').exists())

    def test_real_host_cli_registers_the_same_contract(self):
        request = self.work/'save-request.json'
        request.write_text(json.dumps(self.request))
        host = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, str(host/'rsi-host'), 'save-candidate',
                                 '--request', str(request)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)['host_qualified'])
        self.assertEqual(json.loads((self.work/'RETURN.json').read_text())['task_id'], 'line-1')

