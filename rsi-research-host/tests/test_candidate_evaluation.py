import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile

from rsi_ml.candidate_evaluation import evaluate, gain_report, prepare_startpoint, publish_shared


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
                         'leaderboard_best':{'value':29.8,'verified':True,'verification':'public_board_observed'},
                         'reported_references':[{'id':'external-27b','value':.757,'metric':'unknown',
                            'source':'primary-figure','input_conditions':{'input':'unknown'},'verified':False}]},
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
        self.assertEqual(manifest['frontiers']['reproduced_best']['value'],27)
        reference=manifest['frontiers']['reported_references'][0]
        self.assertEqual(reference['value'],.757);self.assertIsNone(reference['precision'])
        self.assertFalse(reference['verified'])

    def test_scorer_invalid_result_cannot_enter_selection(self):
        self.settings['known_results'] = []
        self.settings['command'] = [sys.executable,'-c',
            "import json,sys;json.dump({'valid':False,'dev_score':99,'salts':['dev']},open(sys.argv[1],'w'))",'{output}']
        with self.assertRaisesRegex(ValueError, 'valid=true'):
            evaluate(self.request())
        self.assertFalse((self.root/'evaluation/RECEIPT.json').exists())

    def test_final_evaluation_executes_once_and_never_uses_development_cache(self):
        counter=self.root/'final-counter.txt'
        code="import json,sys;open(sys.argv[2],'a').write('x');json.dump({'valid':True,'dev_score':28,'salts':['dev']},open(sys.argv[1],'w'))"
        self.settings['command']=[sys.executable,'-c',code,'{output}',str(counter)]
        request={**self.request(evidence='private-final'),'scope':'final'}
        receipt=evaluate(request)
        self.assertEqual(receipt['value'],28);self.assertEqual(receipt['scope'],'final')
        self.assertEqual(receipt['provenance']['kind'],'host_scorer_execution')
        self.assertEqual(evaluate(request),receipt);self.assertEqual(counter.read_text(),'x')
        changed=self.root/'other.txt';changed.write_text('other bytes')
        with self.assertRaises(ValueError):evaluate({**request,'candidate':str(changed)})
        self.assertEqual(counter.read_text(),'x')

    def test_failed_final_attempt_is_not_scored_again(self):
        self.settings['command']=[sys.executable,'-c','raise SystemExit(1)']
        request={**self.request(evidence='failed-final'),'scope':'final'}
        with self.assertRaises(ValueError):evaluate(request)
        self.assertTrue((self.root/'failed-final/FINAL_ATTEMPT.json').is_file())
        with self.assertRaisesRegex(ValueError,'already attempted'):evaluate(request)

    def delivery_settings(self):
        code = ("import json,sys,zipfile;from pathlib import Path;"
                "z=zipfile.ZipFile(sys.argv[1]);"
                "assert z.read('dev.csv')==Path(sys.argv[2]).read_bytes(),'Development predictions differ';"
                "assert {'submission.csv','code/infer.py','DELIVERY.json'}<=set(z.namelist());"
                "json.dump({'valid':True,'delivery_valid':1},open(sys.argv[3],'w'))")
        return {'metric':'delivery_valid','mode':'max','expected':{'delivery_valid':1},
                'command':[sys.executable,'-c',code,'{candidate}','{development_candidate}','{output}']}

    def delivery(self):
        bundle=self.root/'delivery.zip'
        with zipfile.ZipFile(bundle,'w') as z:
            for name,value in [('dev.csv',self.candidate.read_bytes()),('submission.csv',b'test predictions'),
                               ('code/infer.py',b'print(42)'),('DELIVERY.json',b'{}')]:
                z.writestr(name,value)
        return bundle

    def test_incomplete_delivery_preserves_the_host_development_score(self):
        receipt=evaluate({**self.request(), 'delivery_validation':self.delivery_settings()})
        self.assertTrue(receipt['valid']);self.assertEqual(receipt['value'],27)
        self.assertFalse(receipt['delivery']['valid'])
        self.assertTrue((self.root/'evaluation/delivery/REJECTION.json').is_file())

    def test_owned_directory_delivery_is_frozen_as_archive_and_reused_by_content(self):
        directory=self.root/'package'; directory.mkdir()
        with zipfile.ZipFile(self.delivery()) as source:source.extractall(directory)
        request={**self.request(),'delivery_candidate':str(directory),
                 'delivery_validation':self.delivery_settings()}
        first=evaluate(request)
        self.assertTrue(first['delivery']['valid'])
        archive=Path(first['delivery']['candidate']); self.assertTrue(archive.is_file())
        with zipfile.ZipFile(archive) as frozen:
            self.assertEqual(frozen.read('dev.csv'),self.candidate.read_bytes())
            self.assertIn('code/infer.py',frozen.namelist())
        self.assertEqual(evaluate(request)['delivery'],first['delivery'])
        (directory/'code/infer.py').write_text('changed code')
        changed=evaluate(request)
        self.assertTrue(changed['valid']); self.assertEqual(changed['value'],27)
        self.assertFalse(changed['delivery']['valid'])
        self.assertIn('different',changed['delivery']['reason'])

    def test_incomplete_directory_delivery_keeps_development_score(self):
        directory=self.root/'incomplete-package'; directory.mkdir()
        (directory/'dev.csv').write_bytes(self.candidate.read_bytes())
        receipt=evaluate({**self.request(),'delivery_candidate':str(directory),
                          'delivery_validation':self.delivery_settings()})
        self.assertTrue(receipt['valid']); self.assertEqual(receipt['value'],27)
        self.assertFalse(receipt['delivery']['valid'])

    def test_delivery_qualification_freezes_bundle_and_binds_development_predictions(self):
        bundle=self.delivery()
        request={**self.request(),'delivery_candidate':str(bundle),'delivery_validation':self.delivery_settings()}
        receipt=evaluate(request)
        self.assertTrue(receipt['delivery']['valid'])
        qualified=json.loads(Path(receipt['delivery']['receipt']).read_text())
        self.assertEqual(qualified['scope'],'delivery')
        self.assertEqual(qualified['development_candidate'],receipt['candidate'])
        original=Path(receipt['delivery']['candidate']).read_bytes()
        bundle.write_bytes(b'changed after qualification')
        self.assertEqual(Path(receipt['delivery']['candidate']).read_bytes(),original)
        self.assertFalse((self.root/'evaluation/FINAL_ATTEMPT.json').exists())

    def test_bundle_cannot_borrow_a_different_development_score_or_receipt(self):
        bundle=self.delivery();settings=self.delivery_settings()
        first=evaluate({**self.request(),'delivery_candidate':str(bundle),'delivery_validation':settings})
        original_receipt=Path(first['delivery']['receipt']).read_bytes()
        changed=self.root/'higher-score.csv';changed.write_text('other predictions')
        self.settings['known_results']=[]
        self.settings['command']=[sys.executable,'-c',
            "import json,sys;json.dump({'valid':True,'dev_score':99,'salts':['dev']},open(sys.argv[1],'w'))",'{output}']
        settings['known_results']=[{'candidate':first['delivery']['candidate'],'receipt':first['delivery']['receipt']}]
        second=evaluate({**self.request(changed,'other-evaluation'),'delivery_candidate':str(bundle),
                         'delivery_validation':settings})
        self.assertEqual(second['value'],99)
        self.assertFalse(second['delivery']['valid'])
        self.assertEqual(Path(first['delivery']['receipt']).read_bytes(),original_receipt)

    def test_prepare_startpoint_blocks_stale_t0_behind_live_public_frontier_until_admitted_or_excluded(self):
        stale_req = {
            'competition': 'google-verifiable-quantum-circuit-compilation',
            'public_discovery': {
                'fetched_at': '2026-11-17T06:00:00Z',
                'candidates': [{'ref': 'maoxin123/qcc-28-14', 'public_score': 28.14429,
                                'code_url': 'https://www.kaggle.com/code/maoxin123/qcc-28-14', 'title': 'QCC 28.14'}],
            },
            'evaluation': self.settings,
            'evidence': str(self.root / 'prep-stale'),
            'deadline_epoch': time.time() + 20,
            'output': str(self.root / 'STARTPOINT_STALE.json'),
            'candidates': [{'id': 'public-v116', 'role': 'public', 'source_ref': 'old/v116',
                            'candidate': str(self.candidate), 'startpoint': str(self.public)}],
        }
        with self.assertRaisesRegex(ValueError, 'trails live public code badge maoxin123/qcc-28-14'):
            prepare_startpoint(stale_req)

        # Once the top public candidate is admitted & evaluated (or explicitly excluded), startpoint succeeds
        fresh_dir = self.root / 'fresh-pub'; fresh_dir.mkdir()
        fresh_cand = fresh_dir / 'solver.txt'; fresh_cand.write_text('fresh 28.14 bytes')
        fresh_res = self.root / 'fresh-replay.json'
        fresh_res.write_text(json.dumps({'archive': str(fresh_cand), 'valid': True, 'dev_score': 28.15, 'salts': ['dev']}))
        self.settings['known_results'].append({'candidate': str(fresh_cand), 'result': str(fresh_res)})
        admitted_req = {
            **stale_req,
            'evidence': str(self.root / 'prep-fresh'),
            'output': str(self.root / 'STARTPOINT_FRESH.json'),
            'candidates': [
                *stale_req['candidates'],
                {'id': 'qcc-28-14', 'role': 'public', 'source_ref': 'maoxin123/qcc-28-14',
                 'candidate': str(fresh_cand), 'startpoint': str(fresh_dir)},
            ],
        }
        manifest = prepare_startpoint(admitted_req)
        self.assertEqual(manifest['selected']['id'], 'qcc-28-14')
        self.assertFalse(manifest['frontiers']['startpoint_behind_public_badge'])

    def test_reused_host_receipt_hardlinks_immutable_snapshot_without_duplicating_bytes(self):
        counter = self.root / 'eval-count.txt'
        scorer = (
            "import json, sys; from pathlib import Path; "
            "p = Path(sys.argv[2]); p.write_text((p.read_text() if p.exists() else '') + 'x'); "
            "json.dump({'valid': True, 'dev_score': 31, 'salts': ['dev']}, open(sys.argv[1], 'w'))"
        )
        ws_cand = self.root / 'ws_dev.csv'
        ws_cand.write_text('pred-v1')
        ws_bundle = self.root / 'ws_bundle.zip'
        with zipfile.ZipFile(ws_bundle, 'w') as zf:
            zf.writestr('dev.csv', b'pred-v1')
            zf.writestr('submission.csv', b'test-v1')
            zf.writestr('code/infer.py', b'print(1)')
            zf.writestr('DELIVERY.json', b'{}')
        eval_cfg = {'metric': 'dev_score', 'mode': 'max', 'expected': {'salts': ['dev']},
                    'command': [sys.executable, '-c', scorer, '{output}', str(counter)],
                    'known_results': []}
        deliv_cfg = {'metric': 'delivery_valid', 'mode': 'max', 'expected': {'delivery_valid': 1},
                     'command': [sys.executable, '-c',
                                 "import json, sys; json.dump({'valid': True, 'delivery_valid': 1}, open(sys.argv[1], 'w'))",
                                 '{output}'],
                     'known_results': []}

        first_dir = self.root / 'eval-1'
        first = evaluate({
            'candidate': str(ws_cand), 'evaluation': eval_cfg,
            'delivery_candidate': str(ws_bundle), 'delivery_validation': deliv_cfg,
            'workspace': str(self.root), 'evidence': str(first_dir), 'deadline_epoch': time.time() + 20,
        })
        self.assertTrue(first['valid'])
        self.assertTrue(first['delivery']['valid'])
        self.assertFalse(os.path.samefile(ws_cand, first['candidate']))

        # Second evaluation referencing previous host receipt reuses the immutable snapshot via hardlink.
        eval_cfg_reuse = {**eval_cfg, 'known_results': [{'candidate': first['candidate'], 'receipt': str(first_dir / 'RECEIPT.json')}]}
        deliv_cfg_reuse = {**deliv_cfg, 'known_results': [{'candidate': first['delivery']['candidate'], 'receipt': first['delivery']['receipt']}]}
        second_dir = self.root / 'eval-2'
        second = evaluate({
            'candidate': str(ws_cand), 'evaluation': eval_cfg_reuse,
            'delivery_candidate': str(ws_bundle), 'delivery_validation': deliv_cfg_reuse,
            'workspace': str(self.root), 'evidence': str(second_dir), 'deadline_epoch': time.time() + 20,
        })
        self.assertEqual(second['provenance']['kind'], 'previous_host_receipt')
        self.assertEqual(counter.read_text(), 'x')
        self.assertTrue(os.path.samefile(first['candidate'], second['candidate']))
        self.assertTrue(os.path.samefile(first['delivery']['candidate'], second['delivery']['candidate']))

        # Mutating mutable workspace files never mutates frozen snapshots.
        ws_cand.write_text('mutated')
        ws_bundle.write_bytes(b'mutated')
        self.assertEqual(Path(first['candidate']).read_text(), 'pred-v1')
        self.assertEqual(Path(second['candidate']).read_text(), 'pred-v1')

    def test_publish_shared_cli_hardlinks_readonly_and_enforces_boundaries(self):
        host_cli = Path(__file__).resolve().parents[1] / 'rsi-host'
        ws = self.root / 'task-a-ws'
        (ws / 'work/feats').mkdir(parents=True)
        feat_file = ws / 'work/feats/tr_base.bin'
        feat_file.write_bytes(b'feature-payload-123')
        shared_root = self.root / 'shared-cache'
        req_path = self.root / 'pub-req.json'
        req_path.write_text(json.dumps({
            'workspace': str(ws),
            'shared_root': str(shared_root),
            'task_id': 'task-a',
            'items': [{'name': 'base_feats', 'path': 'work/feats'}],
        }))
        proc = subprocess.run(
            [sys.executable, '-B', str(host_cli), 'publish-shared', '--request', str(req_path)],
            capture_output=True, text=True, check=True,
        )
        out = json.loads(proc.stdout)
        self.assertEqual(out['status'], 'published')
        pub_file = shared_root / 'base_feats/tr_base.bin'
        self.assertTrue(pub_file.is_file())
        self.assertTrue(os.path.samefile(feat_file, pub_file))
        self.assertEqual(pub_file.stat().st_mode & 0o222, 0)
        self.assertTrue((shared_root / '.manifests/base_feats.json').is_file())

        # Duplicate target name is rejected (write-once).
        with self.assertRaisesRegex(ValueError, 'already exists'):
            publish_shared({'workspace': str(ws), 'shared_root': str(shared_root), 'task_id': 'task-b',
                            'items': [{'name': 'base_feats', 'path': 'work/feats'}]})

        # Symlink & path escape are rejected.
        (ws / 'link.bin').symlink_to(self.candidate)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            publish_shared({'workspace': str(ws), 'shared_root': str(shared_root), 'task_id': 'task-b',
                            'items': [{'name': 'bad_link', 'path': 'link.bin'}]})
        with self.assertRaisesRegex(ValueError, 'inside the task workspace'):
            publish_shared({'workspace': str(ws), 'shared_root': str(shared_root), 'task_id': 'task-b',
                            'items': [{'name': 'escape', 'path': '../ws_dev.csv'}]})


if __name__ == '__main__':
    unittest.main()
