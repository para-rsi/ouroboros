"""Saved deliveries survive native report failure, without guessing files."""
from pathlib import Path
import unittest
from unittest.mock import patch

import test_director_regressions as fixtures
from rsi_agent.bridge import write_json


class SavedCheckpointTests(unittest.TestCase):
    def test_repeated_saved_candidate_is_idempotent_and_idle_needs_a_reason(self):
        f,c,e,w=self.fixture()
        c.config['research_stop_policy']='fixed-deadline'
        value=f.result('a',9);value['candidate']={'path':str(w/'dev.csv')}
        e.update(status='completed',**{'return':value})
        c.state['candidates']=[{'id':'a','task_id':'a','return':value}]
        c.choose('a',str(w/'dev.csv'),final=False)
        revision=c.state['revision'];saved=dict(c.state['saved_selection'])
        c.choose('a',str(w/'dev.csv'),final=False)
        self.assertEqual(c.state['revision'],revision)
        self.assertEqual(c.state['saved_selection'],saved)
        repeat={'id':'repeat','action':'finish','based_on_revision':revision,
                'reason':'Same candidate','evidence_refs':[],
                'candidate':{'task_id':'a','path':str(w/'dev.csv')}}
        with self.assertRaisesRegex(ValueError,'already saved'):
            c.apply_decision(repeat)
        c.apply_decision({**repeat,'id':'wait-until-closeout','idle_rationale':'No useful additional experiment fits the remaining window'})
        self.assertEqual(c.state['revision'],revision)
        self.assertEqual(c.state['status'],'running')

    def fixture(self):
        owner = fixtures.DirectorRegressionTests('test_D_stop_of_a_pending_line_still_finalizes_its_owned_jobs')
        self.addCleanup(owner.doCleanups)
        f, c = owner.fixture()
        e, w = owner.entry(f,c,'a')
        c.config['evaluation'] = {'metric':'dev','mode':'max','command':['unused']}
        (w/'dev.csv').write_text('saved development file')
        (w/'package').mkdir(); (w/'package/submission.csv').write_text('saved test file')
        result = f.result('a')
        result.update(action='checkpoint', candidate={'path':str(w/'dev.csv'), 'delivery_path':str(w/'package')})
        write_json(w/'CANDIDATE_CHECKPOINT.json',result)
        return f,c,e,w

    def test_nonzero_native_exit_and_truncated_report_recover_only_the_explicit_checkpoint(self):
        f,c,e,w = self.fixture()
        (w/'RETURN.json').write_text('{"partial":')
        write_json(Path(e['evidence'])/'EXIT.json', {'exit_code':1})
        with patch.object(c,'start_evaluation') as evaluate:
            c.collect_return('a',e)
        evaluate.assert_called_once()
        result = evaluate.call_args.args[2]
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['native_exit_code'],1)
        self.assertEqual(result['checkpoint_recovery']['native_exit_code'],1)
        self.assertEqual(result['candidate']['delivery_path'],str(w/'package'))
        self.assertTrue((Path(e['evidence'])/'CANDIDATE_CHECKPOINT.raw.json').exists())

    def test_reserved_closeout_can_validate_a_checkpoint_before_the_total_deadline(self):
        f,c,e,w = self.fixture(); c.state['phase']='closeout'
        write_json(Path(e['evidence'])/'EXIT.json', {'exit_code':-15})
        with patch.object(c,'start_evaluation') as evaluate:
            c.collect_return('a',e,'research_window_closed')
        self.assertEqual(evaluate.call_args.args[2]['status'],'completed')
        self.assertEqual(evaluate.call_args.args[2]['host_stop_reason'],'research_window_closed')

    def test_a_user_stop_does_not_launch_new_evaluation(self):
        f,c,e,w = self.fixture(); c.state.update(status='failed',reason='User stop requested')
        write_json(Path(e['evidence'])/'EXIT.json', {'exit_code':-15})
        with patch.object(c,'start_evaluation') as evaluate, patch.object(c,'close_gpu_jobs',return_value=None):
            c.collect_return('a',e,'Controller closed the run')
        evaluate.assert_not_called()
        self.assertEqual(e['status'],'failed')
        self.assertTrue((w/'CANDIDATE_CHECKPOINT.json').exists())

    def test_unregistered_files_and_foreign_task_checkpoints_do_not_enter_evaluation(self):
        for kind in ('unregistered','wrong-task'):
            with self.subTest(kind=kind):
                f,c,e,w = self.fixture()
                if kind=='unregistered':(w/'CANDIDATE_CHECKPOINT.json').unlink()
                else:
                    from rsi_agent.bridge import read_json
                    value=read_json(w/'CANDIDATE_CHECKPOINT.json');value['task_id']='other'
                    write_json(w/'CANDIDATE_CHECKPOINT.json',value)
                write_json(Path(e['evidence'])/'EXIT.json', {'exit_code':1})
                with patch.object(c,'start_evaluation') as evaluate, patch.object(c,'close_gpu_jobs',return_value=None):
                    c.collect_return('a',e)
                evaluate.assert_not_called()
                self.assertEqual(e['status'],'failed')

    def test_top_three_unavailable_deliveries_fall_back_to_the_qualified_startpoint(self):
        f,c,e,w = self.fixture()
        c.config['selection'] = {'metric':'dev','mode':'max'}
        c.state['candidates'] = []
        for name,score in [('bad-a',90),('bad-b',80),('bad-c',70),('T0',10)]:
            path = f.base/(name+'.csv')
            if name=='T0':path.write_text('verified starting point')
            value = f.result(name,score); value['candidate']={'path':str(path)}
            c.state['candidates'].append({'id':name,'task_id':name,'return':value,
                'source':'host_qualified_startpoint' if name=='T0' else 'research'})
        self.assertTrue(c.choose_best())
        self.assertEqual(c.state['selection']['task_id'],'T0')
        self.assertEqual(c.state['selection_audit']['attempted'],['bad-a','bad-b','bad-c','T0'])
        self.assertEqual(len(c.state['selection_audit']['fallback_rejections']),3)
        from rsi_agent.bridge import read_json
        self.assertEqual(read_json(f.root/'RESULT.json')['reason_code'],'CTRL_RUN_COMPLETED')
        self.assertEqual(read_json(f.root/'RESULT.json')['tag_source'],'SYSTEM_PROBE')

    def test_a_failure_after_final_lock_does_not_select_a_second_candidate(self):
        f,c,e,w = self.fixture()
        c.config['selection'] = {'metric':'dev','mode':'max'}
        value = f.result('a',9); value['candidate']={'path':str(w/'dev.csv')}
        c.state['candidates']=[{'id':'a','task_id':'a','return':value}]
        with patch.object(c,'finish',side_effect=ValueError('post-lock failure')):
            with self.assertRaisesRegex(ValueError,'post-lock failure'):
                c.choose_best()
        self.assertEqual(c.state['selection']['task_id'],'a')

    def test_closeout_without_a_director_selection_keeps_host_qualified_T0(self):
        f,c,e,w = self.fixture()
        c.config['delivery_validation']={'metric':'delivery_valid','mode':'max','command':['unused']}
        c.state['phase']='closeout'
        value=f.result('T0',10)
        value['candidate']={'path':str(w/'dev.csv'),'delivery_path':str(w/'package/submission.csv')}
        value['delivery_validation']={'valid':True}
        c.state['candidates']=[{'id':'T0','task_id':'T0','return':value,'source':'host_qualified_startpoint'}]
        self.assertTrue(c.promote_saved_selection())
        self.assertEqual(c.state['selection']['task_id'],'T0')
        self.assertEqual(Path(c.state['selection']['path']).read_text(),'saved test file')

    def test_operator_stop_does_not_trigger_an_automatic_closeout_selection(self):
        f,c,e,w = self.fixture()
        c.config['delivery_validation']={'metric':'delivery_valid','mode':'max','command':['unused']}
        (c.root/'STOP').touch()
        with patch.object(c,'choose_best') as choose:
            self.assertFalse(c.promote_saved_selection())
        choose.assert_not_called()

    def test_a_failure_after_saved_final_lock_does_not_fall_back(self):
        f,c,e,w = self.fixture()
        c.state['saved_selection']={'task_id':'a','source':str(w/'dev.csv')}
        def failed(*args,**kwargs):
            c.state['selection']={'task_id':'a'}
            raise ValueError('post-lock failure')
        with patch.object(c,'choose',side_effect=failed),patch.object(c,'choose_best') as choose:
            with self.assertRaisesRegex(ValueError,'post-lock failure'):
                c.promote_saved_selection()
        choose.assert_not_called()

    def test_workspace_copy_excludes_parent_checkpoint_and_foreign_checkpoint_still_resumes_output_length(self):
        from rsi_agent.bridge import read_json
        from rsi_agent.director import snapshot
        f, c, e, w = self.fixture()
        write_json(w / 'SAVE.json', {'task_id': 'a'})
        child = f.base / 'child-ws'
        snapshot(w, child, workspace_copy=True)
        self.assertFalse((child / 'CANDIDATE_CHECKPOINT.json').exists())
        self.assertFalse((child / 'SAVE.json').exists())
        # Even if a foreign checkpoint exists on disk, output_length resumes cleanly without poisoning RETURN.raw.json.
        stale = read_json(w / 'CANDIDATE_CHECKPOINT.json')
        stale['task_id'] = 'parent-task'
        write_json(w / 'CANDIDATE_CHECKPOINT.json', stale)
        write_json(Path(e['evidence']) / 'EXIT.json', {
            'exit_code': 1, 'session_id': 'sess-child',
            'native_error': {'message': 'Incomplete response returned, reason: length'},
        })
        e['deadline_epoch'] = f.config['budget']['deadline_epoch']
        with patch.object(c, 'start_evaluation') as evaluate:
            c.collect_return('a', e)
        evaluate.assert_not_called()
        self.assertEqual(e['status'], 'pending')
        self.assertTrue(e['resume'])
        self.assertFalse((Path(e['evidence']) / 'RETURN.raw.json').exists())

    def test_script_written_no_candidate_return_survives_output_length_and_owned_frozen_candidate_accepted(self):
        f, c, e, w = self.fixture()
        (w / 'CANDIDATE_CHECKPOINT.json').unlink()
        neg = f.result('a')
        neg.update(action='finish', status='completed', candidate=None,
                   evaluation={'config': {'metric': 'dev'}, 'results': {'dev': 0}})
        write_json(w / 'RETURN.json', neg)
        write_json(Path(e['evidence']) / 'EXIT.json', {
            'exit_code': 1, 'session_id': 'sess-neg',
            'native_error': {'message': 'Incomplete response returned, reason: length'},
        })
        c.collect_return('a', e)
        self.assertEqual(e['status'], 'completed')
        self.assertIn('output_length_return_recovery', e['return'])
        # Re-reporting this task's own Host-frozen candidate in a later round succeeds.
        f2, c2, e2, w2 = self.fixture()
        frozen_dir = c2.root / 'candidates/a-1'
        frozen_dir.mkdir(parents=True)
        frozen_dev = frozen_dir / 'dev.csv'; frozen_dev.write_text('saved development file')
        frozen_deliv = frozen_dir / 'delivery.zip'; frozen_deliv.write_bytes(b'zip')
        prev = f2.result('a', 9)
        prev['candidate'] = {'path': str(frozen_dev), 'delivery_path': str(frozen_deliv), 'original_path': str(w2 / 'dev.csv')}
        c2.state['candidates'].append({'id': 'a:1', 'task_id': 'a', 'return': prev, 'followups': []})
        (w2 / 'CANDIDATE_CHECKPOINT.json').unlink()
        fin = f2.result('a', 9)
        fin.update(action='finish', candidate=dict(prev['candidate']))
        write_json(w2 / 'RETURN.json', fin)
        write_json(Path(e2['evidence']) / 'EXIT.json', {'exit_code': 0})
        with patch.object(c2, 'start_evaluation') as evaluate2:
            c2.collect_return('a', e2)
        evaluate2.assert_called_once()
        self.assertEqual(evaluate2.call_args.args[2]['candidate']['path'], str(frozen_dev.resolve()))
        self.assertEqual(evaluate2.call_args.args[2]['candidate']['delivery_path'], str(frozen_deliv.resolve()))

