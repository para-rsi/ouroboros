"""Controller fixtures and loopback metering checks, with no model/GPU calls."""
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
import zipfile

from rsi_agent.bridge import read_json, write_json
from rsi_agent.director import Controller, failure, snapshot, validate
from rsi_agent.director_budget import ModelBudget
from rsi_agent.director_native import cli_options


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        for name in ('p', 'm', 'start', 'history'):
            (self.base / name).mkdir()
            (self.base / name / 'INDEX.md').write_text(name)
        (self.base / 'start/solver.py').write_text('print(42)\n')
        (self.base / 'p/SKILL.md').write_text('Frozen method fixture')
        self.root = self.base / 'run'
        self.config = {'schema_version': 1, 'condition': 'D', 'backend': 'simulation', 'max_executors': 2,
            'budget': {'deadline_epoch': time.time() + 30, 'model_requests': 20,
                       'request_bytes': 100000, 'max_output_tokens': 256, 'gpu_seconds': 0},
            'model': {'name': 'fixture', 'base_url': 'http://127.0.0.1:9'},
            'inputs': {'p_path': str(self.base / 'p'), 'm_path': str(self.base / 'm'),
                       'history_paths': [str(self.base / 'history')], 'p_version': 'fixture-p', 'm_version': 'fixture-m'},
            'task': {'question': 'CPU fixture', 'hypothesis': 'fixture', 'startpoint': str(self.base / 'start'),
                     'metrics': {'metric': 'dev'}, 'rules': ['CPU fixture'], 'return_conditions': ['fixture'], 'boundaries': []},
            'simulation': {'decisions': {}, 'tasks': {}}}

    def task(self, name, seconds=10):
        return dict(self.config['task'], id=name, budget={'seconds': seconds})

    def test_readonly_common_input_becomes_a_writable_owned_copy(self):
        source = self.base/'immutable'
        source.mkdir()
        file = source/'solver.py'
        file.write_text('original')
        file.chmod(0o444)
        source.chmod(0o555)
        try:
            destination = self.base/'owned'
            snapshot(source,destination)
            (destination/'solver.py').write_text('changed in owned workspace')
            self.assertEqual(file.read_text(),'original')
            self.assertEqual(file.stat().st_mode & 0o222,0)
        finally:
            source.chmod(0o755)

    def result(self, name, score=1):
        result = failure(name, '')
        result.update(status='completed', conclusion='Explicit synthetic fixture', evidence_level='simulation',
                      evaluation={'config': {'metric': 'dev', 'fixture': True}, 'results': {'dev': score}},
                      candidate={'path': 'solver.py'})
        return result

    def controller(self):
        return Controller(self.root, self.config)

    def test_misspelled_owner_dollar_limit_is_rejected_before_dispatch(self):
        controller=self.controller();task=self.task('a')
        task['budget']['api_usd_cap']=10
        with self.assertRaisesRegex(ValueError,'api_usd_limit'):
            controller.dispatch(task)
        self.assertEqual(controller.state['tasks'],{})

    def test_native_executor_cannot_be_dispatched_with_zero_control_dollars(self):
        controller=self.controller();controller.config['backend']='native'
        task=self.task('a');task['budget']['api_usd_limit']=0
        with self.assertRaisesRegex(ValueError,'control model'):
            controller.dispatch(task)
        self.assertEqual(controller.state['tasks'],{})

    def test_final_selection_keeps_development_score_but_exports_qualified_delivery(self):
        controller=self.controller();controller.dispatch(self.task('a'))
        entry=controller.state['tasks']['a'];work=Path(entry['workspace'])
        work.mkdir(parents=True,exist_ok=True)
        dev=work/'dev.csv';dev.write_text('development predictions')
        bundle=work/'delivery.zip';bundle.write_bytes(b'qualified full delivery fixture')
        result=self.result('a',27)
        result.update(candidate={'path':str(dev),'delivery_path':str(bundle)},
                      delivery_validation={'valid':True,'candidate':str(bundle),'receipt':'Host receipt'})
        entry.update(status='completed', **{'return':result})
        controller.state['candidates']=[{'task_id':'a','return':result}]
        controller.config['delivery_validation']={'metric':'delivery_valid'}
        controller.choose('a',str(dev))
        selected=controller.state['selection']
        self.assertEqual(Path(selected['path']).read_bytes(),bundle.read_bytes())
        self.assertEqual(selected['evaluation']['results']['dev'],27)
        self.assertEqual(selected['source'],str(dev))
        controller.budget.close()

    def test_incomplete_high_score_does_not_displace_a_qualified_lower_score(self):
        controller=self.controller()
        for name,score,complete in [('high',99,False),('ready',27,True)]:
            controller.dispatch(self.task(name));entry=controller.state['tasks'][name]
            Path(entry['workspace']).mkdir(parents=True,exist_ok=True)
            (Path(entry['workspace'])/'solver.py').write_text('solver fixture')
            result=self.result(name,score);result['candidate']['path']=str(Path(entry['workspace'])/'solver.py')
            result['delivery_validation']={'valid':complete,'reason':'missing official-test predictions'}
            if complete:
                bundle=Path(entry['workspace'])/'delivery.zip';bundle.write_bytes(b'full delivery')
                result['candidate']['delivery_path']=str(bundle)
            entry.update(status='completed', **{'return':result})
            controller.state['candidates'].append({'task_id':name,'return':result})
        controller.config['delivery_validation']={'metric':'delivery_valid'}
        controller.config['selection']={'metric':'dev','mode':'max'}
        self.assertTrue(controller.choose_best())
        self.assertEqual(controller.state['selection']['task_id'],'ready')
        self.assertEqual(controller.state['selection_audit']['incomplete_deliveries'][0]['task_id'],'high')
        controller.budget.close()

    def test_rejected_director_delivery_choice_preserves_candidate_and_allows_feedback(self):
        controller=self.controller();controller.dispatch(self.task('a'));entry=controller.state['tasks']['a']
        Path(entry['workspace']).mkdir(parents=True,exist_ok=True)
        (Path(entry['workspace'])/'solver.py').write_text('solver fixture')
        result=self.result('a',99);result['candidate']['path']=str(Path(entry['workspace'])/'solver.py')
        result['delivery_validation']={'valid':False,'reason':'development CSV only'}
        entry.update(status='completed', **{'return':result})
        controller.state['candidates']=[{'task_id':'a','return':result}]
        controller.config['delivery_validation']={'metric':'delivery_valid'}
        with self.assertRaisesRegex(ValueError,'no qualified delivery'):
            controller.choose('a',result['candidate']['path'])
        controller.reject_decision('development CSV only')
        self.assertEqual(controller.state['status'],'running')
        self.assertIsNone(controller.state.get('selection'))
        self.assertEqual(controller.state['candidates'][0]['return']['evaluation']['results']['dev'],99)
        controller.budget.close()

    def test_only_host_qualified_startpoints_are_registered_as_delivery_backups(self):
        controller=self.controller();dev=self.base/'baseline.csv';dev.write_text('baseline predictions')
        bundle=self.base/'baseline.zip';bundle.write_bytes(b'qualified baseline')
        receipt={'metric':'dev','mode':'max','protocol':{},'value':27,'results':{'dev':27},
                 'candidate':str(dev),'delivery':{'valid':True,'candidate':str(bundle),'receipt':'qualified'}}
        write_json(self.root/'inputs/STARTPOINT.json',{'candidates':[
            {'id':'public','evaluation':receipt,'host_evaluation':'public-host-receipt'},
            {'id':'api-reference','evaluation':{**receipt,'delivery':{'valid':False}},'host_evaluation':'api-host-receipt'}]})
        controller.config['delivery_validation']={'metric':'delivery_valid'}
        controller.register_baselines()
        self.assertEqual([r['task_id'] for r in controller.state['candidates']],['baseline-public'])
        result=controller.state['candidates'][0]['return']
        self.assertEqual(Path(result['candidate']['delivery_path']).read_bytes(),bundle.read_bytes())
        self.assertEqual(Path(result['candidate']['path']).parent,Path(result['candidate']['delivery_path']).parent)
        self.assertEqual(result['evaluation']['results']['dev'],27)
        controller.budget.close()

    @unittest.skipUnless(os.environ.get('RSI_TEST_HOST_SOURCE'),'Explicit Host required for delivery integration')
    def test_actual_host_scores_development_and_freezes_the_associated_full_bundle(self):
        dev=self.base/'start/dev.csv';dev.write_text('trace_id,root_code\n1,NONE\n')
        with zipfile.ZipFile(self.base/'start/delivery.zip','w') as z:
            z.writestr('dev.csv',dev.read_bytes());z.writestr('submission.csv','official test fixture')
        score="import json,sys;json.dump({'valid':True,'dev':27},open(sys.argv[1],'w'))"
        replay=("import json,sys,zipfile;from pathlib import Path;"
                "z=zipfile.ZipFile(sys.argv[1]);assert z.read('dev.csv')==Path(sys.argv[2]).read_bytes();"
                "assert z.read('submission.csv');json.dump({'valid':True,'delivery_valid':1},open(sys.argv[3],'w'))")
        self.config.update(condition='S',max_executors=1,independent_tasks=[self.task('a')],
            selection={'metric':'dev','mode':'max'},
            native={'host_source':os.environ['RSI_TEST_HOST_SOURCE'],'host_python':sys.executable},
            evaluation={'metric':'dev','mode':'max','command':[sys.executable,'-c',score,'{output}']},
            delivery_validation={'metric':'delivery_valid','mode':'max',
                'command':[sys.executable,'-c',replay,'{candidate}','{development_candidate}','{output}']})
        result=self.result('a');result['candidate']={'path':'dev.csv','delivery_path':'delivery.zip'}
        self.config['simulation']['tasks']={'a':{'output':result}}
        controller=self.controller();controller.run()
        self.assertEqual(controller.state['status'],'completed')
        selected=controller.state['selection']
        self.assertTrue(selected['delivery_validation']['valid'])
        self.assertEqual(selected['evaluation']['results']['dev'],27)
        saved=controller.state['candidates'][0]['return']['candidate']
        self.assertEqual(Path(saved['path']).parent,Path(saved['delivery_path']).parent)
        with zipfile.ZipFile(selected['path']) as z:self.assertEqual(z.read('dev.csv'),dev.read_bytes())

    def test_solution_api_source_is_part_of_the_frozen_implementation(self):
        self.config['solution_api']={'base_url':'http://127.0.0.1:9'}
        controller=self.controller();frozen=self.root/'implementation/task_api.py'
        self.assertTrue(frozen.is_file());controller.check_implementation()
        frozen.write_text('different API implementation')
        with self.assertRaisesRegex(ValueError,'Implementation changed'):controller.check_implementation()
        controller.budget.close()

    def test_director_artifact_module_is_part_of_the_frozen_implementation(self):
        controller = self.controller()
        self.addCleanup(controller.budget.close)
        frozen = self.root / 'implementation/director_artifacts.py'
        self.assertTrue(frozen.is_file())
        controller.check_implementation()
        frozen.write_text('# altered frozen module\n')
        with self.assertRaisesRegex(ValueError, 'Implementation changed'):
            Controller(self.root, resume=True)

    def test_remote_workspace_identity_handles_real_D_run_and_supported_task_names(self):
        self.root=self.base/'math-D-20261114'
        self.config['native']={'workspace_root':str(self.base/'gpu-workspaces')}
        controller=self.controller()
        for tid in ('t01-27b-letter-readout','T02_free_generation_'+'x'*100):
            task=self.task(tid);controller.dispatch(task)
            entry=controller.state['tasks'][tid];name=Path(entry['workspace']).name
            self.assertIsNotNone(re.fullmatch('[a-z0-9-]{1,65}',name))
            self.assertIn(entry['session'],name)
            controller.dispatch(task)
            self.assertEqual(controller.state['tasks'][tid]['workspace'],entry['workspace'])
        self.assertEqual(len({e['workspace'] for e in controller.state['tasks'].values()}),2)
        controller.budget.close()

    def test_D_gpu_lines_share_group_ledger_with_director_allocations(self):
        self.config.update(max_executors=4,mcp={'binding':{'gpu_mib':4096,'gpu_seconds_budget':100}})
        self.config['budget']['gpu_seconds']=100
        controller=self.controller()
        for index,seconds in enumerate((40,30,20,10)):
            task=self.task('line'+str(index));task['budget']['gpu_seconds']=seconds
            controller.dispatch(task)
        with self.assertRaisesRegex(ValueError,'executor limit'):controller.dispatch(self.task('overflow'))
        bindings=[controller.role_mcp_config(tid,'executor',entry)['mcp']['binding']
                  for tid,entry in controller.state['tasks'].items()]
        self.assertEqual(len({b['gpu_budget_path'] for b in bindings}),1)
        self.assertEqual(len({Path(e['workspace']).name for e in controller.state['tasks'].values()}),4)
        self.assertEqual([b['gpu_owner_seconds_budget'] for b in bindings],[40,30,20,10])
        self.assertTrue(all(b['gpu_seconds_budget']==100 for b in bindings))
        for owner in ('director-0','director-1'):
            b=controller.role_mcp_config(owner,'director',{})['mcp']['binding']
            self.assertEqual(b['gpu_owner_seconds_budget'],0);self.assertEqual(b['gpu_budget_owner'],'director')
        controller.budget.close()

    def test_four_I_instances_keep_equal_gpu_and_request_shares(self):
        self.config.update(condition='I',max_executors=4,selection={'metric':'dev','mode':'max'},
            mcp={'binding':{'gpu_mib':4096,'gpu_seconds_budget':100,'gpu_job_threads_budget':8,'gpu_job_memory_gib_budget':96}})
        self.config['budget'].update(gpu_seconds=100,model_requests=32)
        tasks=[]
        for index in range(4):
            task=self.task('i'+str(index));task['budget'].update(model_requests=8,request_bytes=25000)
            tasks.append(task)
        self.config['independent_tasks']=tasks
        controller=self.controller()
        for task in tasks:controller.dispatch(task)
        for tid,entry in controller.state['tasks'].items():
            b=controller.role_mcp_config(tid,'executor',entry)['mcp']['binding']
            self.assertEqual(b['gpu_owner_seconds_budget'],25)
            self.assertEqual(b['gpu_owner_threads_budget'],2)
            self.assertEqual(b['gpu_owner_memory_gib_budget'],24)
        controller.budget.close()

    def test_I_instances_keep_equal_control_and_solution_dollar_shares(self):
        self.config['budget']['api_usd_limit']=2
        self.config['api_pricing']={'fixture':{'source':'Synthetic price fixture','usage_semantics':'total_tokens',
            'input_usd_per_million':5000,'output_usd_per_million':10000,'max_input_tokens':100,'max_output_tokens':256}}
        self.config.update(condition='I',selection={'metric':'dev','mode':'max'})
        tasks=[self.task('i0'),self.task('i1')]
        for task in tasks:task['budget'].update(model_requests=10,request_bytes=50000)
        self.config['independent_tasks']=tasks
        controller=self.controller()
        for task in tasks:controller.dispatch(task)
        self.assertEqual([controller.budget.owner_limits[t['id']]['api_usd_limit'] for t in tasks],[1,1])
        controller.budget.reserve_api('solution','i0','fixture',10,'task-api/1')
        with self.assertRaisesRegex(ValueError,'Owner API dollar'):
            controller.budget.reserve_api('solution','i0','fixture',10,'task-api/2')
        controller.budget.close()

    def test_checkpoint_continues_same_owner_workspace_deadline_and_preserves_candidate(self):
        self.config.update(condition='S', max_executors=1, independent_tasks=[self.task('a')],
                           selection={'metric':'dev','mode':'max'})
        first = dict(self.result('a',1),action='checkpoint')
        second = dict(self.result('a',2),action='finish')
        self.config['simulation']['tasks'] = {'a':[{'output':first},{'output':second}]}
        controller = self.controller()
        controller.run()
        entry = controller.state['tasks']['a']
        self.assertEqual(entry['native_invocations'],2)
        self.assertEqual(controller.state['selection']['evaluation']['results']['dev'],2)
        first_spec=read_json(self.root/'native/a/SPEC.json')
        second_spec=read_json(self.root/'native/a/round-2/SPEC.json')
        self.assertEqual(first_spec['session'],second_spec['session'])
        self.assertEqual(first_spec['deadline_epoch'],second_spec['deadline_epoch'])
        self.assertEqual(first_spec['workspace'],second_spec['workspace'])
        self.assertEqual(read_json(self.root/'native/a/RETURN.raw.json')['action'],'checkpoint')
        self.assertEqual(len(controller.state['candidates']),2)
        self.assertTrue(Path(controller.state['candidates'][0]['return']['candidate']['path']).is_file())

    def test_hypothesis_handoff_reuses_a_line_without_parallel_duplicate(self):
        controller=self.controller();a=self.task('a');a['line_id']='same-question';controller.dispatch(a)
        b=self.task('b');b['line_id']='same-question'
        with self.assertRaisesRegex(ValueError,'active hypothesis'):controller.dispatch(b)
        controller.state['tasks']['a']['status']='completed';controller.dispatch(b)
        controller.budget.close()

    def test_finish_without_candidate_does_not_silently_end_a_fixed_research_window(self):
        self.config.update(research_stop_policy='fixed-deadline',delivery_reserve_seconds=5)
        controller=self.controller()
        decision={'id':'premature','action':'finish','reason':'No current candidate','evidence_refs':[],
                  'based_on_revision':controller.state['revision']}
        with self.assertRaisesRegex(ValueError,'fixed research window remains open'):controller.apply_decision(decision)
        self.assertEqual(controller.state['status'],'running');controller.budget.close()

    def test_D_executor_finish_returns_control_without_restarting_a_completed_line(self):
        self.config.update(research_stop_policy='fixed-deadline',delivery_reserve_seconds=5)
        controller=self.controller();controller.dispatch(self.task('a'));entry=controller.state['tasks']['a']
        entry.update(evidence=str(self.root/'native/a'),output=str(self.root/'tasks/a/RETURN.json'),
                     deadline_epoch=time.time()+20,native_invocations=1)
        result=self.result('a');result['candidate']['path']=str(self.base/'start/solver.py');result['action']='finish'
        controller.finish_return('a',entry,result)
        self.assertEqual(entry['status'],'completed');self.assertFalse(entry.get('resume_pending',False))
        self.assertEqual(controller.state['status'],'running');self.assertEqual(len(controller.state['candidates']),1)
        controller.budget.close()

    def test_native_breadth_records_deferred_directions_and_requires_idle_reason(self):
        controller=self.controller();controller.config['backend']='native'
        direction={'id':'question-a','hypothesis':'Researcher chosen','expected_gain':'Unknown, evidence needed',
                   'estimated_cost':'Researcher estimate','evidence_refs':[]}
        deferred={**direction,'id':'question-b','hypothesis':'An alternative, not dispatched'}
        task=self.task('a');task['line_id']='question-a'
        decision={'id':'d0','action':'dispatch','tasks':[task],'reason':'Evidence driven fixture',
                  'evidence_refs':[],'based_on_revision':0}
        with self.assertRaisesRegex(ValueError,'opening direction inventory'):controller.apply_decision(decision)
        decision['directions']=[direction,deferred];controller.apply_decision(decision)
        self.assertEqual(len(controller.state['direction_pool'][0]['directions']),2)
        wait={'id':'d1','action':'wait','reason':'Fixture','evidence_refs':[],'based_on_revision':controller.state['revision']}
        with self.assertRaisesRegex(ValueError,'available research slot'):controller.apply_decision(wait)
        wait['idle_rationale']='The unresolved prerequisite makes another allocation uninformative'
        controller.apply_decision(wait);controller.budget.close()

    def test_idle_slot_fraction_counts_time_spent_with_available_capacity(self):
        self.config['max_executors']=4;controller=self.controller();start=controller.config['started_epoch']
        controller.state['research_capacity']={'last_epoch':start,'occupied':0,'slot_seconds':0,'idle_slot_seconds':0}
        with patch('rsi_agent.director.time.time',return_value=start+10):
            controller.dispatch(self.task('a'));controller.dispatch(self.task('b'))
        with patch('rsi_agent.director.time.time',return_value=start+20):controller.publish_live(force=True)
        meter=controller.state['research_capacity']
        self.assertAlmostEqual(meter['slot_seconds'],80)
        self.assertAlmostEqual(meter['idle_slot_fraction'],.75)
        controller.budget.close()

    def test_saved_candidate_plan_is_paired_with_later_report_and_observed_records(self):
        self.config.update(condition='S',max_executors=1,independent_tasks=[self.task('a')],selection={'metric':'dev','mode':'max'})
        first=dict(self.result('a',1),action='checkpoint',next_plan='Measure whether the alternate feature resolves the observed error')
        actual={'what_happened':'Alternate feature was measured and rejected','evidence_refs':['experiment-2.json'],
                'decision_changed':'Kept the original feature'}
        second=dict(self.result('a',2),action='finish',next_plan=None,plan_outcome=actual)
        self.config['simulation']['tasks']={'a':[{'output':first},{'output':second}]}
        controller=self.controller();controller.run()
        record=controller.state['candidates'][0]
        self.assertEqual(record['id'],'a:1');self.assertEqual(record['next_plan'],first['next_plan'])
        pair=record['followups'][0]
        self.assertEqual(pair['researcher_reported_outcome'],actual)
        self.assertEqual(pair['candidate_id'],'a:1')
        self.assertTrue((Path(pair['native_records'])/'RETURN.raw.json').is_file())
        self.assertIsNone(pair['host_evaluation'])  # Self-reported fixture score is not Host verification.
        events=[json.loads(l) for l in (self.root/'events.jsonl').read_text().splitlines()]
        self.assertEqual(sum(e['type']=='candidate.followup' for e in events),1)

    def test_plan_followup_can_use_common_code_without_inventing_code_derivation(self):
        controller=self.controller();controller.dispatch(self.task('a'))
        entry=controller.state['tasks']['a'];work=Path(entry['workspace']);work.mkdir(parents=True)
        candidate=work/'candidate.py';candidate.write_text('baseline')
        evidence=self.root/'native/a';evidence.mkdir(parents=True)
        entry.update(evidence=str(evidence),native_invocations=1)
        result=self.result('a');result.update(candidate={'path':str(candidate)},next_plan='Investigate a fresh construction')
        controller.finish_return('a',entry,result)
        task=self.task('b');task['followup_candidate_id']='a:1';controller.dispatch(task)
        child=controller.state['tasks']['b']
        self.assertEqual(child['plan_followup_candidate_id'],'a:1')
        self.assertNotIn('inherited_candidate_id',child)
        self.assertEqual(child['source'],str(self.root/'inputs/startpoint'))
        controller.budget.close()

    def test_fixed_window_preserves_candidate_when_last_turn_hits_research_deadline(self):
        self.config.update(condition='S',max_executors=1,independent_tasks=[self.task('a')],
            selection={'metric':'dev','mode':'max'},research_stop_policy='fixed-deadline',
            delivery_reserve_seconds=.2)
        self.config['budget']['deadline_epoch']=time.time()+1.2
        self.config['simulation']['tasks']={'a':[{'output':self.result('a',3)},
            {'delay_seconds':5,'omit_output':True,'output':self.result('a',99)}]}
        controller=self.controller()
        controller.run()
        self.assertEqual(controller.state['status'],'completed')
        self.assertEqual(controller.state['selection']['evaluation']['results']['dev'],3)
        self.assertEqual(controller.state['tasks']['a']['native_invocations'],2)

    def test_checkpoint_progress_uses_host_measurement_and_only_own_i_budget(self):
        self.config.update(condition='I',max_executors=2,selection={'metric':'dev_score','mode':'max'})
        self.config['budget'].update(model_requests=4096,request_bytes=1073741824)
        tasks=[self.task(k) for k in ('i1','i2')]
        for task in tasks:task['budget'].update(seconds=43200,model_requests=2048,request_bytes=536870912)
        self.config['independent_tasks']=tasks
        controller=self.controller()
        for task in tasks:controller.dispatch(task)
        write_json(self.root/'inputs/STARTPOINT.json',{'evaluation':{'metric':'dev_score','mode':'max'},
            'selected':{'evaluation':{'value':27.11044}},'frontiers':{
                'leaderboard_best':{'value':29.91,'metric':'dev_score','verified':True}}})
        for tid in ('i1','i2'):
            receipt=self.root/(tid+'-HOST.json');write_json(receipt,{'valid':True,'metric':'dev_score','value':27.11044})
            result=self.result(tid);result['host_evaluation']=str(receipt)
            controller.state['candidates'].append({'task_id':tid,'return':result})
        controller.budget.data['requests']=[{'owner':'i1'} for _ in range(155)]+[{'owner':'i2'} for _ in range(126)]
        controller.budget.data['model_requests']=281
        for tid,used in [('i1',155),('i2',126)]:
            progress=controller.research_progress(tid)
            self.assertEqual(progress['measured_gain_from_startpoint'],0)
            self.assertAlmostEqual(progress['gap_to_known_best'],2.79956)
            self.assertEqual(progress['remaining_model_requests'],2048-used)
            self.assertGreater(progress['remaining_request_fraction'],.9)
            self.assertEqual(progress['request_scope'],'own_independent_allocation')
        controller.budget.close()

    def test_recoverable_native_stream_failure_resumes_original_session_without_reset(self):
        controller=self.controller();controller.dispatch(self.task('a'))
        entry=controller.state['tasks']['a'];work=Path(entry['workspace']);work.mkdir(parents=True)
        evidence=self.root/'native/a';evidence.mkdir(parents=True)
        write_json(evidence/'EXIT.json',{'exit_code':1,'session_id':'actual-session',
            'native_error':{'message':'stream disconnected before completion: stream closed before response.completed'}})
        deadline=time.time()+10
        entry.update(evidence=str(evidence),output=str(work/'RETURN.json'),deadline_epoch=deadline)
        controller.collect_return('a',entry)
        self.assertEqual(entry['status'],'pending');self.assertEqual(entry['session'],'actual-session')
        self.assertTrue(entry['resume']);self.assertEqual(entry['deadline_epoch'],deadline)
        self.assertEqual(entry['return']['native_interruption'],'provider_transport')
        controller.budget.close()

    def test_native_502_resumes_the_same_session_and_preserves_partial_files(self):
        controller=self.controller();controller.dispatch(self.task('a'))
        entry=controller.state['tasks']['a'];work=Path(entry['workspace']);work.mkdir(parents=True)
        (work/'partial.py').write_text('saved before502')
        evidence=self.root/'native/a';evidence.mkdir(parents=True)
        write_json(evidence/'EXIT.json',{'exit_code':1,'session_id':'actual-502-session',
            'native_error':{'message':'unexpected status 502 Bad Gateway: <html>nginx</html>, url: http://model.rsi/v1/responses'}})
        deadline=time.time()+10
        entry.update(evidence=str(evidence),output=str(work/'RETURN.json'),deadline_epoch=deadline)
        controller.collect_return('a',entry)
        self.assertEqual(entry['status'],'pending');self.assertEqual(entry['session'],'actual-502-session')
        self.assertTrue(entry['resume']);self.assertEqual(entry['deadline_epoch'],deadline)
        self.assertEqual(entry['return']['native_interruption'],'provider_transport')
        self.assertEqual((work/'partial.py').read_text(),'saved before502')
        controller.budget.close()

    def test_owner_budget_denial_is_returned_with_group_balance_not_called_a_rate_limit(self):
        controller=self.controller();controller.dispatch(self.task('a'))
        entry=controller.state['tasks']['a'];work=Path(entry['workspace']);work.mkdir(parents=True)
        evidence=self.root/'native/a';evidence.mkdir(parents=True)
        entry.update(evidence=str(evidence),output=str(work/'RETURN.json'),deadline_epoch=time.time()+10)
        controller.budget.denied_reasons['a']='api_dollar_admission: Owner API dollar allocation exhausted'
        controller.collect_return('a',entry,'model_allocation_exhausted')
        denial=entry['return']['budget_denial']
        self.assertIn('Owner API dollar',denial['reason'])
        self.assertIn('Owner API dollar',entry['return']['reason'])
        self.assertIn('group_api_dollars',denial)
        controller.budget.close()

    def test_return_keeps_researcher_claim_next_to_owned_host_resource_snapshot(self):
        controller=self.controller();controller.dispatch(self.task('a'))
        entry=controller.state['tasks']['a'];evidence=self.root/'native/a';evidence.mkdir(parents=True)
        entry['evidence']=str(evidence)
        facts={'checked_epoch':123,'status':{'task_limits':{'gpu_mib':81920},
            'gpu_job_wall_remaining_seconds':7200},'assets':[{'id':'existing-model',
            'complete_on_disk':True,'execution_access':{'gpu3':{'prepare_mode':'existing_path'}}}]}
        write_json(evidence/'RESOURCE_CONTEXT.json',facts)
        result=failure('a','Unknown weights path');result['conclusion']='Model weights unavailable'
        controller.finish_return('a',entry,result)
        saved=read_json(self.root/'tasks/a/RETURN.json')
        self.assertEqual(saved['conclusion'],'Model weights unavailable')
        self.assertEqual(saved['host_resource_facts']['assets'][0]['id'],'existing-model')
        self.assertEqual(saved['host_resource_facts']['task_limits']['gpu_mib'],81920)
        self.assertEqual(read_json(evidence/'RESOURCE_CONTEXT.json'),facts)
        controller.budget.close()

    def test_output_length_resumes_without_changing_cap_deadline_or_partial_files(self):
        controller=self.controller();controller.dispatch(self.task('a'))
        entry=controller.state['tasks']['a'];work=Path(entry['workspace']);work.mkdir(parents=True)
        (work/'partial.py').write_text('saved before truncation')
        evidence=self.root/'native/a';evidence.mkdir(parents=True)
        write_json(evidence/'EXIT.json',{'exit_code':1,'session_id':'original-native',
            'native_error':{'message':'Incomplete response returned, reason: length'}})
        deadline=time.time()+10
        entry.update(evidence=str(evidence),output=str(work/'RETURN.json'),deadline_epoch=deadline,native_invocations=1)
        controller.collect_return('a',entry)
        self.assertEqual(entry['status'],'pending');self.assertTrue(entry['resume'])
        self.assertEqual(entry['session'],'original-native')
        self.assertEqual(entry['return']['native_interruption'],'output_length')
        controller.start_pending()
        spec=read_json(self.root/'native/a/round-2/SPEC.json')
        self.assertEqual(spec['deadline_epoch'],deadline)
        self.assertEqual(spec['max_output_tokens'],256)
        self.assertIn('原输出上限',spec['prompt'])
        self.assertEqual((work/'partial.py').read_text(),'saved before truncation')
        from rsi_agent.director import stop_owned
        stop_owned(entry,controller.processes.get('a'));controller.budget.close()

    def test_empty_codex_return_after_length_retry_resumes_once_with_original_deadline(self):
        controller = self.controller()
        controller.dispatch(self.task('a'))
        entry = controller.state['tasks']['a']
        work = Path(entry['workspace'])
        work.mkdir(parents=True)
        partial = work / 'partial.py'
        partial.write_text('saved before interruption')
        deadline = time.time() + 10
        entry.update(output=str(work / 'RETURN.json'), deadline_epoch=deadline)
        for invocation, failure_code in enumerate(
                ('CODEX_TURN_FAILED', 'CODEX_STRUCTURED_OUTPUT_MISSING', 'CODEX_STRUCTURED_OUTPUT_MISSING'), 1):
            evidence = self.root / 'native/a' / f'round-{invocation}'
            evidence.mkdir(parents=True)
            receipt = {'exit_code': 1, 'failure': failure_code, 'session_id': 'actual-session'}
            if invocation == 1:
                receipt['native_error'] = {'message': 'Incomplete response returned, reason: length'}
            if invocation == 2:
                (work / 'RETURN.json').write_text('{"partial":')
            write_json(evidence / 'EXIT.json', receipt)
            entry.update(evidence=str(evidence), native_invocations=invocation, status='running')
            controller.collect_return('a', entry)
            self.assertEqual(entry['status'], 'pending' if invocation < 3 else 'failed')
            self.assertEqual(entry['session'], 'actual-session')
            self.assertTrue(entry['resume'])
            self.assertEqual(entry['deadline_epoch'], deadline)
            self.assertEqual(partial.read_text(), 'saved before interruption')
            if invocation == 2:
                self.assertEqual((evidence / 'RETURN.raw.json').read_text(), '{"partial":')
                self.assertFalse((work / 'RETURN.json').exists())
        self.assertIn('structured_output_missing', entry['return']['reason'])
        self.assertNotIn('native_interruption', entry['return'])

    def test_director_cli_uses_wall_deadline_unless_turn_limit_is_explicit(self):
        spec = {'native': {}, 'role': 'executor', 'model': 'fixture',
                'max_output_tokens': 256, 'output': '/fixture/result'}
        self.assertIsNone(cli_options(spec)['max_turns'])
        spec['native']['max_turns'] = 48
        self.assertEqual(cli_options(spec)['max_turns'], 48)

    def test_fixed_window_can_resume_for_final_handoff_when_research_turn_has_no_return(self):
        self.config.update(condition='S',max_executors=1,independent_tasks=[self.task('a')],
            selection={'metric':'dev','mode':'max'},research_stop_policy='fixed-deadline',delivery_reserve_seconds=.6)
        self.config['budget']['deadline_epoch']=time.time()+1.5
        self.config['simulation']['tasks']={'a':[{'delay_seconds':5,'omit_output':True},
            {'output':self.result('a',2)}]}
        controller=self.controller();controller.run()
        self.assertEqual(controller.state['status'],'completed')
        self.assertEqual(controller.state['selection']['evaluation']['results']['dev'],2)
        handoff=read_json(self.root/'native/a/round-2/SPEC.json')
        self.assertIn('"delivery_only": true',handoff['prompt'])
        self.assertEqual(handoff['deadline_epoch'],self.config['budget']['deadline_epoch'])

    def test_two_returns_drive_followup_and_explicit_final_selection(self):
        first, second, followup = self.task('a'), self.task('b'), self.task('integrate')
        self.config['simulation'] = {'tasks': {
            'a': {'output': self.result('a'), 'delay_seconds': .05},
            'b': {'output': failure('b', 'fixture execution failure'), 'delay_seconds': .05},
            'integrate': {'output': self.result('integrate', 2)}}, 'decisions': {
                '0': {'output': {'id': 'd0', 'based_on_revision': 0, 'action': 'dispatch', 'reason': 'Different questions', 'evidence_refs': [], 'tasks': [first, second]}},
                '1': {'output': {'id': 'wait', 'based_on_revision': 1, 'action': 'wait', 'reason': 'Await remaining line', 'evidence_refs': []}},
                '2': {'output': {'id': 'd1', 'based_on_revision': 2, 'action': 'dispatch', 'reason': 'Actual failure and successful return require integration',
                            'evidence_refs': ['tasks/a/RETURN.json', 'tasks/b/RETURN.json'], 'tasks': [followup]}},
                '3': {'output': {'id': 'd2', 'based_on_revision': 3, 'action': 'finish', 'reason': 'Returned and rechecked fixture',
                            'evidence_refs': ['tasks/integrate/RETURN.json'],
                            'candidate': {'task_id': 'integrate', 'path': str(self.root / 'tasks/integrate/workspace/solver.py')}}}}}
        controller = self.controller()
        controller.run()
        self.assertEqual(controller.state['status'], 'completed')
        self.assertEqual(controller.state['tasks']['b']['status'], 'failed')
        self.assertEqual(controller.state['selection']['task_id'], 'integrate')
        self.assertNotEqual(controller.state['tasks']['a']['workspace'], controller.state['tasks']['b']['workspace'])
        self.assertFalse(read_json(self.root / 'RESULT.json')['real_minimal_loop_verified'])
        self.assertEqual(read_json(self.root / 'COST.json')['model_requests'], 0)
        self.assertIsNone(read_json(self.root / 'COST.json')['cost_usd'])
        contexts = [read_json(p)['prompt'] for p in (self.root / 'native').glob('director-*/SPEC.json')]
        self.assertTrue(any('fixture execution failure' in context for context in contexts))

    def test_duplicate_dispatch_and_decision_do_not_restart(self):
        controller = self.controller()
        decision = {'id': 'same', 'based_on_revision': 0, 'action': 'dispatch', 'reason': 'fixture', 'evidence_refs': [], 'tasks': [self.task('a')]}
        controller.apply_decision(decision)
        session = controller.state['tasks']['a']['session']
        controller.apply_decision(decision)
        controller.dispatch(self.task('a'))
        self.assertEqual(len(controller.state['tasks']), 1)
        self.assertEqual(controller.state['tasks']['a']['session'], session)
        changed = dict(decision, reason='different action using same id')
        with self.assertRaises(ValueError):
            controller.apply_decision(changed)

    def test_interrupted_return_recovered_without_repeat_launch(self):
        controller = self.controller()
        controller.dispatch(self.task('a'))
        entry = controller.state['tasks']['a']
        work = Path(entry['workspace'])
        work.mkdir(parents=True)
        (work / 'solver.py').write_text('42')
        write_json(work / 'RETURN.json', self.result('a'))
        entry.update(status='running', pid=99999999, process_identity='dead', output=str(work / 'RETURN.json'),
                     evidence=str(self.root / 'native/a'))
        write_json(Path(entry['evidence']) / 'EXIT.json', {'exit_code': 0})
        controller.save()
        resumed = Controller(self.root, resume=True)
        resumed.recover()
        self.assertEqual(resumed.state['tasks']['a']['status'], 'completed')
        self.assertFalse(resumed.processes)
        resumed.dispatch(self.task('a'))
        self.assertEqual(resumed.state['tasks']['a']['status'], 'completed')

    def test_limit_and_shared_source_enforced(self):
        controller = self.controller()
        controller.dispatch(self.task('a'))
        controller.dispatch(self.task('b'))
        with self.assertRaises(ValueError):
            controller.dispatch(self.task('c'))
        self.assertFalse((self.root / 'tasks/c').exists())

    def test_budget_deadline_stops_owned_instance_only(self):
        self.config.update(condition='S', independent_tasks=[self.task('a', .1)])
        self.config['simulation']['tasks']['a'] = {'omit_output': True, 'delay_seconds': 10}
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(30)'])
        try:
            controller = self.controller()
            controller.run()
            self.assertEqual(controller.state['tasks']['a']['status'], 'budget_exhausted')
            self.assertIsNone(unrelated.poll())
        finally:
            unrelated.terminate()
            unrelated.wait()

    def test_failed_native_return_is_not_success(self):
        self.config.update(condition='S', independent_tasks=[self.task('a')])
        self.config['simulation']['tasks']['a'] = {'output': self.result('a'), 'exit_code': 1}
        controller = self.controller()
        controller.run()
        self.assertEqual(controller.state['status'], 'failed')
        self.assertIsNone(controller.state['tasks']['a']['return']['candidate'])
        self.assertTrue((self.root / 'tasks/a/workspace/RETURN.json').exists())

    def test_unevaluated_candidate_is_not_a_valid_final_delivery(self):
        self.config.update(condition='S', independent_tasks=[self.task('a')])
        result = self.result('a')
        result['evaluation'] = {'config': None, 'results': None}
        self.config['simulation']['tasks']['a'] = {'output': result}
        controller = self.controller()
        controller.run()
        self.assertEqual(controller.state['status'], 'failed')
        self.assertIn('no recorded evaluation', controller.state['tasks']['a']['return']['reason'])
        self.assertTrue((self.root / 'tasks/a/workspace/RETURN.json').exists())

    def test_independent_selection_uses_only_development_metric(self):
        self.config.update(condition='I', selection={'metric': 'dev', 'mode': 'max'},
                           independent_tasks=[dict(self.task(n), budget={'seconds': 10, 'model_requests': 10, 'request_bytes': 50000}) for n in ('a', 'b')])
        self.config['simulation']['tasks'] = {n: {'output': self.result(n, score)} for n, score in [('a', 2), ('b', 1)]}
        controller = self.controller()
        controller.run()
        self.assertEqual(controller.state['selection']['task_id'], 'a')
        spec = read_json(self.root / 'native/b/SPEC.json')
        self.assertNotIn('feedback', spec['prompt'])
        self.assertEqual(controller.budget.owner_limits['a']['model_requests'], 10)

    def test_resume_keeps_deadline_and_rejects_changed_inputs(self):
        controller = self.controller()
        changed = copy.deepcopy(self.config)
        changed['budget']['deadline_epoch'] += 100
        with self.assertRaises(ValueError):
            Controller(self.root, changed, resume=True)
        self.assertEqual(controller.config['budget']['deadline_epoch'], self.config['budget']['deadline_epoch'])

    def test_unbound_gpu_or_missing_deadline_rejected(self):
        for key, value in [('gpu_seconds', 1), ('deadline_epoch', None)]:
            config = copy.deepcopy(self.config)
            config['budget'][key] = value
            with self.assertRaises(ValueError):
                validate(config)

    def test_native_has_no_recursive_agent_tools(self):
        options = cli_options({'native': {}, 'role': 'executor', 'model': 'fixture', 'max_output_tokens': 256, 'output': '/fixture/result'})
        self.assertEqual(options['tools'], 'Read,Edit,Bash')
        self.assertEqual(options['disallowed_tools'], 'Agent,Task,TeamCreate,TeamDelete,SendMessage')
        self.assertIn('task_id', options['json_schema']['required'])

    def test_exact_input_paths_and_budget_limits_are_visible(self):
        controller = self.controller()
        manifest = read_json(self.root / 'inputs/manifest.json')
        self.assertTrue((Path(manifest['p_path']) / 'INDEX.md').exists())
        self.assertTrue((Path(manifest['startpoint']) / 'solver.py').exists())
        context = controller.budget_context()
        self.assertEqual(context['limits']['model_requests'], 20)
        self.assertEqual(context['remaining']['model_requests'], 20)
        task = dict(self.task('a'), startpoint=manifest['startpoint'])
        controller.dispatch(task)

    def test_stop_marker_does_not_claim_deadline_exhaustion(self):
        controller = self.controller()
        write_json(self.root / 'STOP', {'requested': True})
        controller.run()
        self.assertEqual(controller.state['status'], 'failed')
        self.assertEqual(controller.state['reason'], 'User stop requested')

    def test_director_uses_native_bash_and_declares_readonly_working_directories(self):
        options = cli_options({'native': {}, 'role': 'director', 'model': 'fixture', 'max_output_tokens': 256, 'output': '/fixture/result'})
        self.assertEqual(options['tools'], 'Read,Bash')
        self.assertEqual(options['allowed_tools'], 'Read,Bash')
        self.assertIn('based_on_revision', options['json_schema']['required'])

    def test_late_success_interrupts_old_director_and_cannot_redispatch_stale_work(self):
        self.config['simulation'] = {'tasks': {
            'a': {'output': failure('a', 'allocation_deadline'), 'delay_seconds': .05},
            'b': {'output': self.result('b', 80), 'delay_seconds': .6}}, 'decisions': {
            '0': {'output': {'id': 'initial', 'based_on_revision': 0, 'action': 'dispatch', 'reason': 'Two lines', 'evidence_refs': [], 'tasks': [self.task('a'), self.task('b')]}},
            '1': {'delay_seconds': 5, 'output': {'id': 'stale', 'based_on_revision': 1, 'action': 'dispatch', 'reason': 'Old running snapshot', 'evidence_refs': [], 'tasks': [self.task('unwanted')]}},
            '2': {'output': {'id': 'choose', 'based_on_revision': 2, 'action': 'finish', 'reason': 'Late actual return', 'evidence_refs': ['tasks/b/RETURN.json'], 'candidate': {'task_id': 'b', 'path': str(self.root / 'tasks/b/workspace/solver.py')}}}}}
        controller = self.controller()
        began = time.time()
        controller.run()
        self.assertEqual(controller.state['status'], 'completed')
        self.assertLess(time.time() - began, 4)
        self.assertNotIn('unwanted', controller.state['tasks'])
        superseded = [e for e in controller.state['director_history'].values() if e['status'] == 'superseded']
        self.assertEqual(len(superseded), 1)
        self.assertTrue(Path(superseded[0]['evidence'], 'SPEC.json').exists())
        self.assertEqual(controller.state['selection']['task_id'], 'b')
        self.assertIn('Late actual return', controller.state['decisions']['choose']['reason'])

    def test_stale_decision_is_rejected_before_any_task_is_dispatched(self):
        controller = self.controller()
        controller.state['revision'] = 2
        with self.assertRaisesRegex(ValueError, 'Stale'):
            controller.apply_decision({'id': 'old', 'based_on_revision': 1, 'action': 'dispatch', 'reason': 'Old snapshot', 'evidence_refs': [], 'tasks': [self.task('bad')]})
        self.assertFalse(controller.state['tasks'])

    def test_live_view_updates_actual_budget_and_return_state(self):
        controller = self.controller()
        self.assertEqual(read_json(self.root / 'live/COST.json')['remaining']['model_requests'], 20)
        controller.budget.reserve('fixture-owner', 123)
        controller.state['revision'] = 2
        controller.publish_live(force=True)
        current = read_json(self.root / 'live/COST.json')
        self.assertEqual(current['remaining']['model_requests'], 19)
        self.assertEqual(current['remaining']['request_bytes'], 99877)
        self.assertTrue(current['view_only'])
        self.assertEqual(read_json(self.root / 'live/STATE.json')['revision'], 2)

    def test_research_request_reserve_can_only_be_spent_by_closeout_director(self):
        self.config['closeout'] = {'seconds': 5, 'model_requests': 3}
        controller = self.controller()
        self.assertEqual(controller.budget_context()['research_remaining']['model_requests'], 17)
        for _ in range(17):
            self.assertIsNotNone(controller.budget.reserve('research', 1))
        self.assertIsNone(controller.budget.reserve('research', 1))
        self.assertEqual(controller.budget.data['model_requests'], 17)
        controller.enter_closeout()
        with self.assertRaisesRegex(ValueError, 'Closeout'):
            controller.dispatch(self.task('too-late'))
        controller.budget.owner_phases['final-director'] = 'closeout'
        for _ in range(3):
            self.assertIsNotNone(controller.budget.reserve('final-director', 1))
        self.assertIsNone(controller.budget.reserve('final-director', 1))
        self.assertEqual(controller.budget.data['model_requests'], 20)

    def _run_at_research_cutoff(self, controller, last_research_owner):
        actual_time = time.time
        real_start = controller.start
        cutoff = None

        def start_and_advance(owner, *args, **kwargs):
            nonlocal cutoff
            real_start(owner, *args, **kwargs)
            if owner == last_research_owner:
                cutoff = controller.research_deadline()

        def now():
            # The real clock still bounds a stalled fixture.
            return max(actual_time(), cutoff or 0)

        with patch('rsi_agent.director.time.time', side_effect=now), \
             patch.object(controller, 'start', side_effect=start_and_advance):
            controller.run()
        self.assertIsNotNone(cutoff, f'{last_research_owner} never started')

    def test_time_reserve_stops_research_and_director_explicitly_finishes(self):
        self.config['closeout'] = {'seconds': 1, 'model_requests': 3}
        self.config['simulation'] = {'tasks': {'a': {'output': self.result('a'), 'delay_seconds': .05}}, 'decisions': {
            '0': {'output': {'id': 'start', 'based_on_revision': 0, 'action': 'dispatch', 'reason': 'fixture', 'evidence_refs': [], 'tasks': [self.task('a')]}},
            '1': {'delay_seconds': 5, 'output': {'id': 'too-late', 'based_on_revision': 1, 'action': 'dispatch', 'reason': 'obsolete quota', 'evidence_refs': [], 'tasks': [self.task('bad')]}},
            '2': {'output': {'id': 'final', 'based_on_revision': 2, 'action': 'finish', 'reason': 'Use reserved closing budget', 'evidence_refs': ['tasks/a/RETURN.json'], 'candidate': {'task_id': 'a', 'path': str(self.root / 'tasks/a/workspace/solver.py')}}}}}
        controller = self.controller()
        self._run_at_research_cutoff(controller, 'director-1')
        self.assertEqual(controller.state['status'], 'completed')
        self.assertEqual(controller.state['phase'], 'closeout')
        self.assertNotIn('bad', controller.state['tasks'])
        self.assertEqual(controller.state['selection']['task_id'], 'a')

    def test_terminal_resume_keeps_result_and_cost_without_starting_models(self):
        self.config.update(condition='S', independent_tasks=[self.task('a')])
        self.config['simulation']['tasks']['a'] = {'output': self.result('a')}
        self.controller().run()
        before = {name: (self.root / name).read_bytes() for name in ('COST.json', 'RESULT.json')}
        resumed = Controller(self.root, resume=True)
        resumed.run()
        self.assertEqual(before, {name: (self.root / name).read_bytes() for name in before})
        self.assertFalse(resumed.processes)

    def test_old_446_second_estimate_cannot_dispatch_with_only_6_seconds_left(self):
        self.config['closeout'] = {'seconds': 5, 'model_requests': 3}
        controller = self.controller()
        deadline = self.config['budget']['deadline_epoch']
        with patch('rsi_agent.director.time.time', return_value=deadline - 4):
            with self.assertRaisesRegex(ValueError, 'Closeout'):
                controller.apply_decision({'id': 'late', 'based_on_revision': 0, 'action': 'dispatch',
                    'reason': 'Incorrect old remaining budget estimate', 'evidence_refs': [], 'tasks': [self.task('bad', 100)]})
        self.assertFalse(controller.state['tasks'])

    def test_closeout_stops_active_research_and_records_explicit_director_failure(self):
        self.config['closeout'] = {'seconds': 1, 'model_requests': 3}
        self.config['simulation'] = {'tasks': {'a': {'omit_output': True, 'delay_seconds': 30}}, 'decisions': {
            '0': {'output': {'id': 'start', 'based_on_revision': 0, 'action': 'dispatch', 'reason': 'fixture', 'evidence_refs': [], 'tasks': [self.task('a', seconds=30)]}},
            '2': {'output': {'id': 'explicit-failure', 'based_on_revision': 2, 'action': 'finish', 'reason': 'No evaluated candidate before closeout', 'evidence_refs': ['tasks/a/RETURN.json'], 'candidate': None}}}}
        controller = self.controller()
        self._run_at_research_cutoff(controller, 'a')
        self.assertEqual(controller.state['status'], 'failed')
        self.assertEqual(controller.state['tasks']['a']['status'], 'budget_exhausted')
        self.assertIn('explicit-failure', controller.state['decisions'])
        self.assertTrue(all(e['status'] != 'running' for e in controller.state['director_history'].values()))

    def test_native_initialization_preserves_readonly_files_and_accepts_aliases(self):
        resource = self.base / 'resource.json'
        resource.write_text('{"historical_asset":true}\n')
        self.config.update(backend='native', native={'readonly_paths': [str(resource),
            {'source': str(self.base/'history'), 'target': '/logical/history'}]})
        with patch('rsi_agent.director.validate', side_effect=lambda config: config), \
             patch.object(Controller, 'prepare_inputs'):
            controller = self.controller()
            self.assertEqual(read_json(self.root/'CONFIG.json')['condition'], 'D')
            self.assertEqual(resource.read_text(), '{"historical_asset":true}\n')
            controller.budget.close()

    def test_native_alias_source_cannot_expose_run_and_sibling_results(self):
        self.config.update(backend='native', native={'readonly_paths': [
            {'source': str(self.base), 'target': '/logical/shared'}]})
        with patch('rsi_agent.director.validate', side_effect=lambda config: config):
            with self.assertRaisesRegex(ValueError, 'sibling investigators'):
                self.controller()

    def test_native_inputs_cannot_expose_private_final_holdout(self):
        secret=self.base/'history/private-gold.json';secret.write_text('{"gold":"private"}')
        self.config.update(backend='native',native={'readonly_paths':[str(self.base/'history')]},
            final_evaluation={'evidence':str(self.base/'host-final'),'private_paths':[str(secret)]})
        with patch('rsi_agent.director.validate',side_effect=lambda config:config):
            with self.assertRaisesRegex(ValueError,'Private final holdout'):
                self.controller()

    @unittest.skipUnless(os.environ.get('RSI_TEST_HOST_SOURCE'),'Explicit Host required for final evaluation')
    def test_final_host_evaluation_runs_after_workers_close_without_research_feedback(self):
        self.config.update(condition='S',max_executors=1,independent_tasks=[self.task('a')])
        self.config['simulation']['tasks']={'a':{'output':self.result('a',1)}}
        counter=self.base/'private-final-counter'
        code="import json,sys;open(sys.argv[2],'a').write('x');json.dump({'valid':True,'heldout_score':.5},open(sys.argv[1],'w'))"
        self.config.update(native={'host_source':os.environ['RSI_TEST_HOST_SOURCE']},
            final_evaluation={'evidence':str(self.base/'host-only-final'),
                'evaluation':{'metric':'heldout_score','mode':'max','command':[sys.executable,'-c',code,'{output}',str(counter)]}})
        controller=self.controller();controller.run()
        result=read_json(self.root/'RESULT.json')
        self.assertEqual(result['final_evaluation']['status'],'evaluated')
        self.assertFalse(result['final_evaluation']['feedback_to_researcher'])
        self.assertTrue(all(p.poll() is not None for p in controller.processes.values()))
        self.assertEqual(result['candidate']['validation']['results']['dev'],1)
        self.assertNotIn('heldout_score',json.dumps(read_json(self.root/'tasks/a/RETURN.json')))
        # Recover a missing summary from the Host receipt without rescoring.
        result.pop('final_evaluation');write_json(self.root/'RESULT.json',result)
        Controller(self.root,resume=True).run();self.assertEqual(counter.read_text(),'x')
        self.assertEqual(read_json(self.root/'RESULT.json')['final_evaluation']['status'],'evaluated')

    def test_untested_model_does_not_block_first_authorized_native_validation(self):
        config = copy.deepcopy(self.config)
        config['budget']['api_usd_limit']=1
        config['api_pricing']={'fixture':{'source':'Synthetic fixture','usage_semantics':'total_tokens',
            'input_usd_per_million':.1,'output_usd_per_million':.1,'max_input_tokens':1000,'max_output_tokens':256}}
        config.update(backend='native', authorization_ref='test-only authorization fixture',
                      closeout={'seconds':5,'model_requests':2,'api_usd':.25},
                      native={'host_source': str(self.base), 'claude': sys.executable, 'python': sys.executable},
                      preflight_path=str(self.base / 'PREFLIGHT.json'))
        preflight = {'status': 'untested', 'blockers': [], 'versions': {'host_source': str(self.base)},
                     'checks': [{'name': 'namespace', 'status': 'pass'}] + [
                         {'name': 'budget.' + k, 'status': 'pass', 'evidence': v} for k, v in config['budget'].items()],
                     'untested': ['model_backend', 'asset_load_execution']}
        write_json(config['preflight_path'], preflight)
        validate(config)  # No native process or model call is made by validation.
        preflight['blockers'] = ['missing_budget']
        write_json(config['preflight_path'], preflight)
        with self.assertRaises(ValueError):
            validate(config)

    def test_native_comparison_rejects_agent_decides_before_any_model_call(self):
        config=copy.deepcopy(self.config)
        config.update(backend='native',research_stop_policy='agent-decides')
        with self.assertRaisesRegex(ValueError,'fixed-deadline'):
            validate(config)


class StreamingControllerTests(unittest.TestCase):
    setUp = ControllerTests.setUp

    def test_live_gpu_publication_cannot_serialize_a_mutating_stream_record(self):
        first_seen = threading.Event()
        release = threading.Event()
        second_seen = threading.Event()
        client_errors = []

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(b'data: {"message":{"usage":{"input_tokens":7}}}\n')
                self.wfile.flush()
                if release.wait(5):
                    self.wfile.write(b'data: {"usage":{"output_tokens":3}}\n'
                                     b'data: {"type":"message_stop"}\n')
                    self.wfile.flush()

        upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)
        controller = Controller(self.root, self.config)
        controller.config['budget']['gpu_seconds'] = 10
        controller.budget.config['model']['base_url'] = f'http://127.0.0.1:{upstream.server_port}'
        port = controller.budget.start('synthetic-only-key')
        self.addCleanup(controller.budget.close)

        def client():
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/messages',
                    data=json.dumps({'model': 'fixture', 'max_tokens': 32}).encode(),
                    headers={'X-RSI-Owner': 'e'})
                with opener.open(request, timeout=8) as response:
                    for line in response:
                        if b'input_tokens' in line:
                            first_seen.set()
                        if b'output_tokens' in line:
                            second_seen.set()
            except Exception as error:
                client_errors.append(error)

        worker = threading.Thread(target=client)
        worker.start()
        self.addCleanup(worker.join, 5)
        self.addCleanup(release.set)
        self.assertTrue(first_seen.wait(5))
        original = write_json
        main_thread = threading.current_thread()

        def streaming_write(path, value):
            if Path(path) != controller.budget.path or threading.current_thread() != main_thread:
                return original(path, value)
            # Pause the actual JSON traversal after the first usage key. The
            # upstream adds output_tokens while this iterator is still open.
            parts = []
            in_usage = False
            for part in json.JSONEncoder(ensure_ascii=False).iterencode(value):
                parts.append(part)
                if part == '"usage"':
                    in_usage = True
                elif in_usage and part == '"input_tokens"':
                    release.set()
                    self.assertTrue(second_seen.wait(5))
                    in_usage = False
            release.set()
            self.assertTrue(second_seen.wait(5))
            return original(path, json.loads(''.join(parts)))

        with patch('rsi_agent.director_budget.write_json', side_effect=streaming_write):
            controller.publish_live(force=True)
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(client_errors, [])
        controller.budget.close()
        ledger = read_json(controller.budget.path)
        self.assertEqual((ledger['input_tokens'], ledger['output_tokens']), (7, 3))
        self.assertTrue(ledger['requests'][0]['finished'])

    def test_controller_failure_keeps_the_original_traceback_before_cleanup(self):
        controller = Controller(self.root, self.config)
        with patch.object(controller, 'start_director', side_effect=RuntimeError('stream fixture failure')):
            controller.run()
        events = [json.loads(line) for line in (self.root/'events.jsonl').read_text().splitlines()]
        failure_event = next(row for row in events if row['type'] == 'controller.failed')
        self.assertIn('start_director', failure_event['traceback'])
        self.assertIn('RuntimeError: stream fixture failure', failure_event['traceback'])
        self.assertEqual(read_json(self.root/'RESULT.json')['status'], 'failed')


class BudgetTests(unittest.TestCase):
    def test_concurrent_admission_shared_caps_and_unknown_usage(self):
        with tempfile.TemporaryDirectory() as folder:
            config = {'started_epoch': time.time(), 'budget': {'deadline_epoch': time.time() + 10,
                      'model_requests': 3, 'request_bytes': 100}, 'model': {}}
            budget = ModelBudget(folder, config)
            budget.owner_limits['a'] = {'model_requests': 1}
            self.assertIsNotNone(budget.reserve('a', 10))
            self.assertIsNone(budget.reserve('a', 10))
            results = []
            threads = [threading.Thread(target=lambda: results.append(budget.reserve('b', 10))) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(sum(r is not None for r in results), 2)
            self.assertEqual(read_json(Path(folder) / 'COST.json')['model_requests'], 3)
            self.assertIsNone(budget.data['input_tokens'])
            reopened = ModelBudget(folder, config)
            self.assertIsNone(reopened.reserve('b', 1))

    def test_loopback_gateway_captures_real_http_usage_and_retry(self):
        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                self.server.seen.append((self.path, request['max_tokens']))
                body = b'data: {"message":{"model":"synthetic-actual","usage":{"input_tokens":7,"cache_read_input_tokens":2}}}\n\ndata: {"usage":{"output_tokens":3}}\n\n'
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(body)
        upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        upstream.seen = []
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)
        with tempfile.TemporaryDirectory() as folder:
            config = {'started_epoch': time.time(), 'model': {'name': 'fixture', 'base_url': f'http://127.0.0.1:{upstream.server_port}'},
                      'budget': {'deadline_epoch': time.time() + 10, 'model_requests': 1,
                                 'request_bytes': 10000, 'max_output_tokens': 256}}
            budget = ModelBudget(folder, config)
            port = budget.start('synthetic-only-key')
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/messages',
                      data=json.dumps({'model': 'fixture', 'max_tokens': 1000}).encode(), headers={'X-RSI-Owner': 'a'})
            try:
                with opener.open(request) as response:
                    self.assertIn(b'synthetic-actual', response.read())
                with self.assertRaises(urllib.error.HTTPError) as error:
                    opener.open(request)
                self.assertEqual(error.exception.code, 429)
            finally:
                budget.close()
            self.assertEqual(upstream.seen, [('/v1/messages', 256)])
            self.assertEqual(budget.data['input_tokens'], 7)
            self.assertEqual(budget.data['output_tokens'], 3)
            self.assertIsNone(budget.data['cost_usd'])
            self.assertEqual(budget.data['requests'][0]['usage']['cache_read_input_tokens'], 2)


if __name__ == '__main__':
    unittest.main()
