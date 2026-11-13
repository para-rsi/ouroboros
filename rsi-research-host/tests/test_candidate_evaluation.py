import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from rsi_ml.candidate_evaluation import evaluate, gain_report, prepare_startpoint


class CandidateEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.public = self.root / 'public'
        self.public.mkdir()
        self.candidate = self.public / 'solver.txt'
        self.candidate.write_text('public bytes')
        self.result = self.root / 'old-replay.json'
        self.result.write_text(json.dumps({'archive': str(self.candidate), 'valid': True,
            'dev_score': 27, 'salts': ['dev']}))
        self.settings = {'metric': 'dev_score', 'mode': 'max', 'command': ['/must-not-run'],
            'expected': {'salts': ['dev']},
            'known_results': [{'candidate': str(self.candidate), 'result': str(self.result)}]}

    def request(self, candidate=None, evidence='evaluation'):
        return {'candidate': str(candidate or self.candidate), 'evaluation': self.settings,
            'workspace': str(self.root), 'evidence': str(self.root/evidence), 'deadline_epoch': time.time()+20}

    def test_reuses_bound_replay_and_rejects_protocol_changes(self):
        receipt = evaluate(self.request())
        self.assertEqual(receipt['value'], 27)
        self.assertEqual(receipt['provenance']['kind'], 'admitted_existing_replay')
        self.assertEqual(Path(receipt['candidate']).read_text(), 'public bytes')
        self.settings['expected']['salts'] = ['different']
        with self.assertRaisesRegex(ValueError, 'different scoring protocol'):
            evaluate(self.request())

    def test_changed_candidate_runs_host_scorer_instead_of_inheriting_old_score(self):
        changed = self.root/'changed.txt'
        changed.write_text('a different implementation')
        code = "import json,sys;json.dump({'valid':True,'dev_score':28,'salts':['dev']},open(sys.argv[1],'w'))"
        self.settings['command'] = [sys.executable, '-c', code, '{output}']
        receipt = evaluate(self.request(changed))
        self.assertEqual(receipt['value'], 28)
        self.assertEqual(receipt['provenance']['kind'], 'host_scorer_execution')

    def test_prepares_strong_public_startpoint_and_reproduction_has_zero_research_gain(self):
        old = self.root/'initial'
        old.mkdir()
        artifact = old/'solver.txt'
        artifact.write_text('initial bytes')
        result = self.root/'initial-replay.json'
        result.write_text(json.dumps({'archive':str(artifact),'valid':True,'dev_score':25,'salts':['dev']}))
        self.settings['known_results'].append({'candidate':str(artifact),'result':str(result)})
        manifest = prepare_startpoint({'evaluation':self.settings,'evidence':str(self.root/'prepare'),
            'frontiers':{'public_page_best':{'value':27.001,'verified':False,'verification':'page_badge_not_replayed'},
                         'leaderboard_best':{'value':29.8,'verified':True,'verification':'public_board_observed'}},
            'deadline_epoch':time.time()+20,'output':str(self.root/'STARTPOINT.json'),'candidates':[
                {'id':'initial','role':'initial','candidate':str(artifact),'startpoint':str(old)},
                {'id':'public','role':'public','candidate':str(self.candidate),'startpoint':str(self.public)}]})
        self.assertEqual(manifest['selected']['id'], 'public')
        gain = gain_report(manifest['selected']['evaluation'], manifest)
        self.assertEqual((gain['total_gain'],gain['public_gain'],gain['research_gain']),(2,2,0))
        self.assertEqual(manifest['frontiers']['reproduced_public_best']['value'],27)
        self.assertTrue(manifest['frontiers']['reproduced_public_best']['verified'])
        self.assertFalse(manifest['frontiers']['public_page_best']['verified'])
        self.assertEqual(manifest['frontiers']['leaderboard_best']['value'],29.8)

    def test_scorer_invalid_result_cannot_enter_selection(self):
        self.settings['known_results'] = []
        self.settings['command'] = [sys.executable,'-c',
            "import json,sys;json.dump({'valid':False,'dev_score':99,'salts':['dev']},open(sys.argv[1],'w'))",'{output}']
        with self.assertRaisesRegex(ValueError, 'valid=true'):
            evaluate(self.request())
        self.assertFalse((self.root/'evaluation/RECEIPT.json').exists())


if __name__ == '__main__':
    unittest.main()
