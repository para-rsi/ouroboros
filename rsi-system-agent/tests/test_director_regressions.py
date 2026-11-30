"""Failure transitions from the real D run; no research model/GPU calls."""
import json
import os
import subprocess
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import test_director as fixtures
from rsi_agent.bridge import process_identity, read_json, write_json
from rsi_agent.director import Controller, defer_transport_retry, failure, native_recovery_reason

HOST = os.environ.get('RSI_TEST_HOST_SOURCE', '')


class DirectorRegressionTests(unittest.TestCase):
    def test_empty_transport_retry_keeps_director_revision_and_audits_the_failure(self):
        for executor in ('claude', 'codex'):
            with self.subTest(executor=executor):
                f, c = self.fixture()
                entry, work = self.entry(f, c, 'a')
                evidence = Path(entry['evidence'])
                reset = 'API Error: Connection dropped (ECONNRESET)'
                receipt = {'exit_code':1, 'session_id':'original-session'}
                if executor == 'claude':
                    (evidence/'events.jsonl').write_text(json.dumps(
                        {'type':'result','is_error':True,'subtype':'success','result':reset})+'\n')
                else:
                    receipt['native_error'] = {'message':'stream disconnected before completion: error sending request'}
                write_json(evidence/'EXIT.json', receipt)
                entry['plan_followup_candidate_id']='existing'
                c.state['candidates'].append({'id':'existing','task_id':'seed','return':f.result('seed'),'followups':[]})
                revision = c.state['revision']
                deadline = entry['deadline_epoch']
                now = time.time()
                c.collect_return('a', entry)
                self.assertEqual(entry['status'], 'pending')
                self.assertEqual(entry['session'], 'original-session')
                self.assertEqual(entry['deadline_epoch'], deadline)
                self.assertEqual(entry['transport_retry_delay'], 2)
                self.assertGreaterEqual(entry['transport_retry_at'], now+2)
                self.assertEqual(c.state['revision'], revision)
                self.assertEqual(c.state['candidates'][0]['followups'], [])
                last=json.loads((f.root/'events.jsonl').read_text().splitlines()[-1])
                self.assertFalse(last['feedback_changed'])
                self.assertEqual(last['return']['native_interruption'], 'provider_transport')
                self.assertEqual(read_json(f.root/'tasks/a/RETURN.json')['native_records'], str(evidence))
                # A reloaded controller honors the persisted delay; the other slot can work.
                resumed=Controller(f.root,resume=True)
                self.addCleanup(resumed.budget.close)
                resumed.dispatch(f.task('b'))
                with patch.object(resumed,'start') as start:
                    resumed.start_pending()
                    self.assertEqual([v.args[0] for v in start.call_args_list], ['b'])
                with patch('rsi_agent.director.time.time',return_value=entry['transport_retry_at']+.01), patch.object(resumed,'start') as start:
                    resumed.start_pending()
                    self.assertIn('a',[v.args[0] for v in start.call_args_list])
                # A real research checkpoint must still be visible to the Director.
                (work/'solver.py').write_text('fixture')
                checkpoint=f.result('a')
                checkpoint.update(action='checkpoint',candidate={'path':str(work/'solver.py')})
                c.finish_return('a',entry,checkpoint)
                self.assertEqual(c.state['revision'],revision+1)
                self.assertNotIn('transport_retry_at',entry)
                self.assertEqual(len(c.state['candidates'][0]['followups']),1)

    def test_transport_expiry_and_permanent_errors_notify_the_director(self):
        f, c = self.fixture()
        entry, _ = self.entry(f, c, 'a')
        evidence = Path(entry['evidence'])
        message='API Error: Connection dropped (ECONNRESET)'
        for event in ({'type':'result','is_error':False,'result':message},
                      {'type':'result','is_error':True,'result':message,'api_error_status':429},
                      {'type':'result','is_error':True,'result':'401 authentication: '+message}):
            write_json(evidence/'EXIT.json',{'exit_code':1,'session_id':'old'})
            (evidence/'events.jsonl').write_text(json.dumps(event)+'\n')
            self.assertIsNone(native_recovery_reason(evidence))
        # Transient upstream Codex 429 Too Many Requests (without quota exhaustion) resumes with backoff.
        write_json(evidence/'EXIT.json',{'exit_code':1,'session_id':'old','failure':'CODEX_TURN_FAILED',
                                         'native_error':{'message':'exceeded retry limit, last status: 429 Too Many Requests'}})
        self.assertEqual(native_recovery_reason(evidence),'provider_transport')
        # Quota exhaustion with 429 text remains non-retryable.
        write_json(evidence/'EXIT.json',{'exit_code':1,'session_id':'old','failure':'CODEX_TURN_FAILED',
                                         'native_error':{'message':'429 Too Many Requests: insufficient_quota'}})
        self.assertIsNone(native_recovery_reason(evidence))
        write_json(evidence/'EXIT.json',{'exit_code':1,'native_error':{'message':message}})
        revision=c.state['revision']
        c.collect_return('a',entry)
        self.assertEqual(entry['status'],'failed')  # No resumable session.
        self.assertEqual(c.state['revision'],revision+1)
        write_json(evidence/'EXIT.json',{'exit_code':1,'session_id':'old','native_error':{'message':message}})
        entry['deadline_epoch']=time.time()+.2
        c.collect_return('a',entry)
        self.assertEqual(entry['status'],'failed')  # No time left for a retry.
        self.assertEqual(c.state['revision'],revision+2)
        entry['deadline_epoch']=time.time()+30
        c.collect_return('a',entry)
        self.assertEqual(entry['status'],'pending')
        with patch('rsi_agent.director.time.time',return_value=entry['deadline_epoch']+1),patch.object(c,'start') as start:
            c.start_pending()
            start.assert_not_called()
        self.assertEqual(entry['status'],'budget_exhausted')
        self.assertEqual(c.state['revision'],revision+3)

    def test_backoff_caps_and_closeout_supersedes_a_waiting_director(self):
        f,c=self.fixture()
        d={'owner':'director-0','status':'pending','feedback_revision':0,'phase':'research',
           'deadline_epoch':time.time()+500}
        for expected in (2,4,8,16,32,60,60):
            self.assertTrue(defer_transport_retry(d))
            self.assertEqual(d['transport_retry_delay'],expected)
        c.state['director']=d
        with patch('rsi_agent.director.stop_owned') as stop:
            c.enter_closeout()
            stop.assert_not_called()
        self.assertEqual(d['status'],'superseded')
        self.assertEqual(c.state['phase'],'closeout')
        self.assertNotIn('transport_retry_at',d)

    def test_restored_director_backoff_yields_immediately_to_a_real_result(self):
        f,c=self.fixture()
        seed,work=self.entry(f,c,'seed')
        ev=f.root/'native/director-0'
        write_json(ev/'EXIT.json',{'exit_code':1,'session_id':'same-session',
                                    'native_error':{'message':'stream disconnected before completion'}})
        d={'owner':'director-0','status':'running','pid':99999998,'process_identity':'exited',
           'phase':'research','feedback_revision':c.state['revision'],'evidence':str(ev),
           'output':str(f.root/'director/director-0/DECISION.json'),'deadline_epoch':c.config['budget']['deadline_epoch']}
        c.state.update(director=d,director_invocations=1)
        c.save()
        restored=Controller(f.root,resume=True)
        self.addCleanup(restored.budget.close)
        restored.recover()
        pending=restored.state['director']
        self.assertEqual((pending['status'],pending['session']),('pending','same-session'))
        due=pending['transport_retry_at']
        restored.recover()
        self.assertEqual(pending['transport_retry_at'],due)
        candidate=f.result('seed')
        path=work/'solver.py';path.write_text('fixture');candidate['candidate']['path']=str(path)
        restored.finish_return('seed',restored.state['tasks']['seed'],candidate)
        revision=restored.state['revision']
        restored.config['simulation']['decisions'][str(revision)]={'output':{
            'id':'use-new-result','action':'finish','based_on_revision':revision,'reason':'new evidence',
            'evidence_refs':[],'candidate':{'task_id':'seed','path':str(path)}}}
        restored.run()
        self.assertEqual(restored.state['status'],'completed')
        self.assertEqual(restored.state['director_history']['director-0']['status'],'superseded')
        self.assertEqual(restored.state['director']['owner'],'director-1')
        self.assertIn('use-new-result',restored.state['decisions'])

    def test_director_run_resumes_legacy_cc_failure_in_the_same_session(self):
        f,c=self.fixture()
        entry,work=self.entry(f,c,'seed')
        path=work/'solver.py';path.write_text('fixture')
        candidate=f.result('seed');candidate['candidate']['path']=str(path)
        c.finish_return('seed',entry,candidate)
        revision=c.state['revision']
        c.config['simulation']['decisions'][str(revision)]={}
        calls=[]
        def start(owner,role,workspace,prompt,output,entry,fixture=None):
            calls.append((time.time(),owner,entry['session'],entry['deadline_epoch']))
            ev=f.root/'native'/owner
            ev=ev if len(calls)==1 else ev/'round-2'
            write_json(ev/'SPEC.json',{'workspace':str(workspace)})
            if len(calls)==1:
                write_json(ev/'EXIT.json',{'exit_code':1,'session_id':'actual-cc-session'})
                (ev/'events.jsonl').write_text(json.dumps({'type':'result','is_error':True,
                    'result':'API Error: Connection dropped (ECONNRESET)'})+'\n')
            else:
                self.assertEqual(len(calls),2)
                self.assertTrue(entry['resume'])
                self.assertEqual(json.loads(prompt)['native_interruption'],'provider_transport')
                write_json(ev/'EXIT.json',{'exit_code':0})
                write_json(output,{'id':'finish','action':'finish','based_on_revision':revision,
                    'reason':'validated fixture','evidence_refs':[],'candidate':{'task_id':'seed','path':str(path)}})
            entry.update(owner=owner,status='running',evidence=str(ev),output=str(output))
            c.processes[owner]=Mock()
            c.processes[owner].poll.return_value=0
        with patch.object(c,'start',side_effect=start):
            c.run()
        self.assertEqual(c.state['status'],'completed')
        self.assertEqual([row[1] for row in calls],['director-0','director-0'])
        self.assertEqual(calls[1][2],'actual-cc-session')
        self.assertGreaterEqual(calls[1][0]-calls[0][0],2)
        self.assertEqual(calls[0][3],calls[1][3])

    def test_director_prompt_projects_large_records_but_preserves_full_live_evidence(self):
        f,c=self.fixture();e,w=self.entry(f,c,'a');e['status']='completed'
        value=f.result('a',2);value['conclusion']='evidence '*30000
        value['evaluation']['config']['known_results']=['raw history '*10000]
        e['return']=value
        c.state['decisions']={'old':{'id':'old','action':'dispatch','reason':'long reason '*10000,
            'based_on_revision':0,'evidence_refs':[],'tasks':[e['task']]}}
        c.config['simulation']['decisions'][str(c.state['revision'])]={}
        c.state['last_rejection']={'reason':'obsolete admission failure','revision':-1,'phase':'research'}
        c.publish_live(force=True)
        with patch.object(c,'start') as start:
            c.start_director()
        prompt=start.call_args.args[3];context=json.loads(prompt.splitlines()[-1])
        self.assertLess(len(prompt),20000)
        self.assertIsNone(context['last_rejection'])
        self.assertEqual(c.state['last_rejection']['reason'],'obsolete admission failure')
        self.assertEqual(context['feedback']['a']['return']['evaluation']['results']['dev'],2)
        self.assertEqual(read_json(c.root/'live/STATE.json')['tasks']['a']['return']['conclusion'],value['conclusion'])
        self.assertEqual(e['return']['evaluation']['config']['known_results'],value['evaluation']['config']['known_results'])

    def test_live_feedback_separates_current_recovery_from_the_old_failed_return(self):
        f,c=self.fixture();e,w=self.entry(f,c,'a')
        old=failure('a','output length');old['native_interruption']='output_length'
        e.update(status='running',pid=os.getpid(),process_identity=process_identity(os.getpid()),
                 native_invocations=2,**{'return':old})
        view=c.task_feedback('a',e)
        self.assertIsNone(view['return'])
        self.assertEqual(view['previous_return'],old)
        self.assertTrue(view['execution']['host_process_alive'])
        self.assertTrue(view['execution']['workspace_exists_on_host'])
        self.assertEqual(view['execution']['workspace_access'],'not_mounted_while_active')
        self.assertTrue(view['execution']['recovery_in_progress'])
        c.publish_live(force=True)
        self.assertIsNone(read_json(c.root/'live/STATE.json')['tasks']['a']['return'])
        e['status']='failed'
        self.assertEqual(c.task_feedback('a',e)['return'],old)

    def test_idle_director_review_is_bounded_only_when_executor_slots_are_empty(self):
        f,c=self.fixture();c.config['backend']='native';c.config['director_idle_turn_seconds']=10
        entry={'deadline_epoch':c.config['budget']['deadline_epoch']}
        with patch('rsi_agent.director.time.time',return_value=100):self.assertFalse(c.director_review_due(entry))
        with patch('rsi_agent.director.time.time',return_value=111):self.assertTrue(c.director_review_due(entry))
        e,w=self.entry(f,c,'a')
        with patch('rsi_agent.director.time.time',return_value=112):self.assertFalse(c.director_review_due(entry))
        self.assertNotIn('idle_since_epoch',entry)
        self.assertEqual(entry['deadline_epoch'],c.config['budget']['deadline_epoch'])

    def test_idle_review_resumes_the_native_session_without_a_new_budget(self):
        f,c=self.fixture();work=f.root/'director/control';work.mkdir(parents=True)
        evidence=f.root/'native/director-control';evidence.mkdir(parents=True)
        write_json(evidence/'SPEC.json',{'prompt':'Frozen original control prompt','workspace':str(work)})
        write_json(evidence/'NATIVE_SESSION.json',{'actual_session':'same-native-session'})
        entry={'owner':'director-control','status':'running','session':'logical-session',
               'evidence':str(evidence),'output':str(work/'DECISION.json'),
               'deadline_epoch':c.config['budget']['deadline_epoch']}
        before=c.budget.data['model_requests'];deadline=c.config['budget']['deadline_epoch']
        with patch('rsi_agent.director_turns.stop_owned'),patch.object(c,'start') as start:
            c.review_idle_director(entry)
        self.assertEqual(entry['session'],'same-native-session');self.assertTrue(entry['resume'])
        self.assertEqual(start.call_args.args[0],'director-control')
        self.assertIn('control_turn_review',start.call_args.args[3])
        self.assertEqual(c.config['budget']['deadline_epoch'],deadline)
        self.assertEqual(c.budget.data['model_requests'],before)

    def test_idle_review_accepts_an_already_written_decision(self):
        f,c=self.fixture();work=f.root/'director/control';work.mkdir(parents=True)
        evidence=f.root/'native/director-control';evidence.mkdir(parents=True)
        write_json(evidence/'SPEC.json',{'prompt':'Original','workspace':str(work)})
        decision={'id':'ready','action':'wait','based_on_revision':c.state['revision'],
                  'reason':'Wait for a specific external condition','evidence_refs':[]}
        write_json(work/'DECISION.json',decision)
        entry={'owner':'director-control','status':'running','evidence':str(evidence),'output':str(work/'DECISION.json')}
        with patch('rsi_agent.director_turns.stop_owned'),patch.object(c,'start') as start:
            c.review_idle_director(entry)
        start.assert_not_called();self.assertIn('ready',c.state['decisions'])

    def test_missing_director_receipt_preserves_helper_diagnostics(self):
        f,c=self.fixture()
        evidence=f.root/'native/director-fixture';evidence.mkdir(parents=True)
        (evidence/'helper.log').write_text('Host rejected request before payload launch')
        c.state['director']={'status':'running','owner':'director-fixture','phase':'research',
            'feedback_revision':c.state['revision'],'evidence':str(evidence),'output':str(f.root/'DECISION.json')}
        process=Mock();process.poll.return_value=1;process.wait.return_value=1
        c.processes['director-fixture']=process
        with patch.object(c,'recover'):
            c.run()
        result=read_json(c.root/'RESULT.json')
        self.assertEqual(result['status'],'failed')
        self.assertIn('before Host exit receipt',result['error']['code'])
        self.assertIn('helper.log',result['error']['code'])
        self.assertEqual((evidence/'helper.log').read_text(),'Host rejected request before payload launch')

    def test_cpu_native_pending_lines_receive_the_saved_candidate_entrypoint(self):
        f,c=self.fixture()
        c.config.update(backend='native',max_executors=4,native={'host_source':str(f.base/'host')})
        for key in ('model_requests','request_bytes'):
            c.config['budget'].pop(key)
        for index in range(4):
            c.dispatch(f.task('cpu-'+str(index)))
        with patch.object(c,'start') as start:
            c.start_pending()
        self.assertEqual(start.call_count,4)
        for call in start.call_args_list:
            context=json.loads(call.args[3].splitlines()[-1])
            self.assertEqual(context['save_candidate']['command'],
                ['python3','-B',str(f.base/'host/rsi-host'),'save-candidate','--request','SAVE.json'])
            self.assertTrue((Path(call.args[2])/'TASK.json').is_file())

    def test_unexpected_executor_start_error_persists_a_failed_controller_result(self):
        f,c=self.fixture()
        c.config.update(condition='S',independent_tasks=[f.task('a')])
        with patch.object(c,'start_pending',side_effect=UnboundLocalError('CPU startup fixture')):
            c.run()
        result=read_json(c.root/'RESULT.json')
        self.assertEqual(result['status'],'failed')
        self.assertIn('UnboundLocalError',result['error']['code'])
        self.assertEqual(read_json(c.root/'STATE.json')['status'],'failed')

    def fixture(self, condition='D'):
        f = fixtures.ControllerTests('test_final_selection_keeps_development_score_but_exports_qualified_delivery')
        f.setUp(); self.addCleanup(f.doCleanups)
        if condition == 'I':
            tasks = [f.task(name) for name in ('a', 'b')]
            for task in tasks:
                for key in ('model_requests', 'request_bytes'):
                    task['budget'][key] = f.config['budget'][key] // 2
            f.config.update(condition='I', independent_tasks=tasks, selection={'metric':'dev','mode':'max'})
        c = f.controller(); self.addCleanup(c.budget.close)
        return f, c

    def entry(self, f, c, name):
        task = next((t for t in c.config.get('independent_tasks', []) if t['id']==name), f.task(name))
        c.dispatch(task); e=c.state['tasks'][name]; w=Path(e['workspace']); w.mkdir(parents=True)
        (w/'control').mkdir(); (w/'artifacts').mkdir()
        evidence=f.root/'native'/name; evidence.mkdir(parents=True)
        e.update(evidence=str(evidence), output=str(w/'RETURN.json'),
                 deadline_epoch=time.time()+30, native_invocations=1)
        return e, w

    def test_terminal_return_cleans_only_its_owner_and_checkpoint_preserves_jobs(self):
        for status in ('completed', 'failed', 'budget_exhausted'):
            with self.subTest(status=status):
                f,c=self.fixture(); e,w=self.entry(f,c,'a'); self.entry(f,c,'b')
                with patch.object(c,'close_gpu_jobs',return_value=None) as close:
                    c.finish_return('a',e,failure('a','terminal fixture',status))
                close.assert_called_once()
                self.assertEqual(close.call_args.kwargs['workspaces'],[str(w)])
        f,c=self.fixture(); e,w=self.entry(f,c,'a'); (w/'solver.py').write_text('saved candidate')
        result=f.result('a'); result.update(action='checkpoint', candidate={'path':str(w/'solver.py')})
        with patch.object(c,'close_gpu_jobs') as close:
            c.finish_return('a',e,result)
        self.assertEqual(e['status'],'pending'); self.assertTrue(e['resume_pending'])
        close.assert_not_called()

    def test_D_stop_of_a_pending_line_still_finalizes_its_owned_jobs(self):
        f,c=self.fixture(); task=f.task('not-started'); c.dispatch(task)
        entry=c.state['tasks'][task['id']]
        with patch.object(c,'close_gpu_jobs',return_value=None) as close:
            c.apply_decision({'id':'stop-pending','action':'stop','task_ids':[task['id']],
                'based_on_revision':c.state['revision'],'reason':'Cancel this line','evidence_refs':[]})
        self.assertEqual(entry['status'],'failed')
        close.assert_called_once()
        self.assertEqual(close.call_args.kwargs['workspaces'],[entry['workspace']])

    def test_directory_missing_or_foreign_delivery_does_not_erase_development_return(self):
        for delivery in ('directory','missing','foreign'):
            with self.subTest(delivery=delivery):
                f,c=self.fixture(); e,w=self.entry(f,c,'a'); (w/'dev.csv').write_text('development bytes')
                package=w/'delivery'
                if delivery=='directory':package.mkdir(); (package/'submission.csv').write_text('test bytes')
                if delivery=='foreign':package=f.base/'outside'; package.mkdir()
                result=f.result('a'); result['candidate']={'path':'dev.csv','delivery_path':str(package)}
                write_json(w/'RETURN.json',result); write_json(Path(e['evidence'])/'EXIT.json',{'exit_code':0})
                c.config['evaluation']={'metric':'dev','mode':'max','command':['unused']}
                with patch.object(c,'start_evaluation') as evaluate:
                    c.collect_return('a',e)
                evaluate.assert_called_once()
                preserved=evaluate.call_args.args[2]
                self.assertEqual(preserved['status'],'completed')
                self.assertEqual(preserved['candidate']['path'],str(w/'dev.csv'))
                if delivery=='foreign':
                    self.assertNotIn('delivery_path',preserved['candidate'])
                    self.assertIn('outside',preserved['delivery_input_error'])

    def test_D_successor_gets_terminal_material_readonly_and_I_and_active_peers_stay_isolated(self):
        for condition, source_status, visible in [('D','failed',True),('D','completed',True),
                                                   ('D','running',False),('I','failed',False)]:
            with self.subTest(condition=condition, source_status=source_status):
                f,c=self.fixture(condition); a,source=self.entry(f,c,'a'); a['status']=source_status
                (source/'bundle').mkdir(); (source/'bundle/dev.csv').write_text('previous-line prediction')
                b,work=self.entry(f,c,'b')
                b['task']['rules'].append('Read source package at '+str(source/'bundle'))
                with patch('rsi_agent.director.subprocess.Popen',return_value=SimpleNamespace(pid=0)):
                    c.start('b','executor',work,'handoff fixture',work/'RETURN.json',b,fixture={})
                spec=read_json(Path(b['evidence'])/'SPEC.json')
                self.assertEqual(str(source) in spec['readonly'],visible)

    @unittest.skipUnless(HOST, 'Explicit Host needed for actual cleanup CLI integration')
    def test_owner_budget_exhaustion_releases_real_shared_ledger_without_stopping_peer(self):
        sys.path.insert(0,str(Path(HOST)/'src'))
        from rsi_ml import gpu_budget
        f,c=self.fixture(); a,work=self.entry(f,c,'a'); b,peer=self.entry(f,c,'b')
        ledger=f.root/'control/GPU_BUDGET.json'
        def binding(owner):
            return {'deadline_epoch':time.time()+30,'gpu_mib':1024,'gpu_seconds_budget':100,
                    'gpu_budget_path':str(ledger),'gpu_budget_owner':owner,
                    'gpu_job_threads_budget':8,'gpu_job_memory_gib_budget':96}
        for owner,w in [('a',work),('b',peer)]:
            write_json(w/'control/BASELINE_SUPPORT.json',binding(owner))
            gpu_budget.reserve(w,binding(owner),'job-'+owner,30,resources={'threads':3,'memory_gib':32})
        replay=f.root/'evaluation-replay';(replay/'control').mkdir(parents=True)
        write_json(replay/'control/BASELINE_SUPPORT.json',binding('a'))
        gpu_budget.reserve(replay,binding('a'),'replay-a',30,resources={'threads':2,'memory_gib':32})
        # The actual Host CLI uses an isolated, empty scheduler ledger. No card
        # scan, SSH, model, or physical accelerator operation is needed.
        pool=f.base/'pool.json'; write_json(pool,{'reservations':{}})
        environment=f.base/'environment.json'; write_json(environment,{'GPU_SCHED_STATE':str(pool)})
        c.config.update(backend='native',native={'host_source':HOST,'python':sys.executable},
                        mcp={'host_environment_file':str(environment)})
        c.config['budget']['gpu_seconds']=100
        write_json(Path(a['evidence'])/'EXIT.json',{'exit_code':0})
        c.budget.denied_reasons['a']='api_dollar_admission: Owner API dollar allocation exhausted'
        c.collect_return('a',a,'model_allocation_exhausted')
        value=gpu_budget.snapshot(work,binding('a'))
        self.assertEqual(value['jobs']['job-a']['reserved_seconds'],0)
        self.assertEqual(value['jobs']['job-a']['reserved_resources'],{})
        self.assertEqual(value['jobs']['replay-a']['reserved_seconds'],0)
        self.assertEqual(value['jobs']['job-b']['reserved_seconds'],30)
        self.assertEqual(value['jobs']['job-b']['reserved_resources']['threads'],3)
        self.assertEqual(b['status'],'pending')

    @unittest.skipUnless(HOST, 'Explicit Host needed for actual namespace handoff integration')
    def test_terminal_D_material_is_readable_but_not_writable_in_the_real_namespace(self):
        sys.path.insert(0,str(Path(HOST)/'control/housing-v3-ds41-20261023'))
        import ds41_runtime
        for condition, visible in [('D',True),('I',False)]:
            with self.subTest(condition=condition):
                f,c=self.fixture(condition); a,source=self.entry(f,c,'a'); a['status']='failed'
                marker=source/'partial.txt'; marker.write_text('actual previous-line artifact')
                b,work=self.entry(f,c,'b')
                with patch('rsi_agent.director.subprocess.Popen',return_value=SimpleNamespace(pid=0)):
                    c.start('b','executor',work,'read previous package',work/'RETURN.json',b,fixture={})
                spec=read_json(Path(b['evidence'])/'SPEC.json')
                output=work/'probe.json'
                code=("import json;from pathlib import Path;"
                      "p=Path("+repr(str(marker))+");d={'exists':p.exists()};\n"
                      "if p.exists():\n d['text']=p.read_text()\n try:p.write_text('changed');d['readonly']=False\n except OSError:d['readonly']=True\n"
                      "Path("+repr(str(output))+").write_text(json.dumps(d))")
                native={'python':sys.executable,'host_source':HOST,'executor':'codex',
                        'codex':os.environ.get('RSI_TEST_CODEX',sys.executable)}
                spawned=[];popen=subprocess.Popen
                def launch(*args,**kwargs):
                    process=popen(*args,**kwargs);spawned.append(process);return process
                try:
                    with patch.object(ds41_runtime.subprocess,'Popen',side_effect=launch):
                        result=ds41_runtime.run_turn(work,f.root/'namespace-probe', 'CPU handoff probe',
                            'no-model-'+condition,False,time.time()+30,threads=1,memory_gib=4,
                            readonly_extra=[*spec['readonly'],Path(sys.executable).parent.parent],
                            command_override=[sys.executable,'-c',code],
                            execution={'native':native,'cli':{'model':'no-model'}})
                finally:
                    from rsi_ml.native_execution import terminate_tree
                    for process in reversed(spawned):
                        if process.poll() is None:terminate_tree(process.pid)
                        process.wait(timeout=3)
                        for stream in (process.stdin,process.stdout,process.stderr):
                            if stream is not None:stream.close()
                self.assertEqual(result['exit_code'],0)
                observed=read_json(output);self.assertEqual(observed['exists'],visible)
                if visible:
                    self.assertEqual(observed['text'],'actual previous-line artifact')
                    self.assertTrue(observed['readonly'])
                self.assertEqual(marker.read_text(),'actual previous-line artifact')

    @unittest.skipUnless(HOST, 'Explicit Host needed for S/I/D return-to-selection integration')
    def test_directory_return_through_real_Host_evaluation_and_selection_in_S_I_D(self):
        for condition in ('S','I','D'):
            with self.subTest(condition=condition):
                f=fixtures.ControllerTests('test_final_selection_keeps_development_score_but_exports_qualified_delivery')
                f.setUp(); self.addCleanup(f.doCleanups)
                names=['a'] if condition=='S' else ['a','b']
                tasks=[f.task(name) for name in names]
                for i,name in enumerate(names,1):
                    dev=f.base/'start'/('dev-'+name+'.txt');dev.write_text(str(i))
                    package=f.base/'start'/('package-'+name);(package/'code').mkdir(parents=True)
                    (package/'dev.csv').write_bytes(dev.read_bytes())
                    (package/'submission.csv').write_text('official-test-fixture-'+name)
                    (package/'code/infer.py').write_text('print(42)')
                    result=f.result(name,i);result['candidate']={'path':dev.name,'delivery_path':package.name}
                    f.config['simulation']['tasks'][name]={'output':result}
                score="import json,sys;from pathlib import Path;json.dump({'valid':True,'dev':float(Path(sys.argv[1]).read_text())},open(sys.argv[2],'w'))"
                qualify=("import json,sys,zipfile;from pathlib import Path;z=zipfile.ZipFile(sys.argv[1]);"
                         "assert z.read('dev.csv')==Path(sys.argv[2]).read_bytes();"
                         "assert z.read('submission.csv');assert z.read('code/infer.py');"
                         "json.dump({'valid':True,'delivery_valid':1},open(sys.argv[3],'w'))")
                f.config.update(condition=condition,max_executors=len(names),
                    native={'host_source':HOST,'host_python':sys.executable},
                    evaluation={'metric':'dev','mode':'max','command':[sys.executable,'-c',score,'{candidate}','{output}']},
                    delivery_validation={'metric':'delivery_valid','mode':'max','command':[
                        sys.executable,'-c',qualify,'{candidate}','{development_candidate}','{output}']})
                if condition in ('S','I'):
                    if condition=='I':
                        for task in tasks:
                            for key in ('model_requests','request_bytes'):
                                task['budget'][key]=f.config['budget'][key]//2
                    f.config.update(independent_tasks=tasks,selection={'metric':'dev','mode':'max'})
                else:
                    f.config['simulation']['decisions']={
                        '0':{'output':{'id':'open','action':'dispatch','based_on_revision':0,
                            'reason':'Open two different fixture hypotheses','evidence_refs':[],'tasks':tasks}},
                        '1':{'output':{'id':'wait','action':'wait','based_on_revision':1,
                            'reason':'Wait for second Host receipt','evidence_refs':[]}},
                        '2':{'output':{'id':'select','action':'finish','based_on_revision':2,
                            'reason':'Both candidates qualified; choose larger measured fixture score',
                            'evidence_refs':[],'candidate':{'task_id':'b','path':str(f.root/'candidates/b-1/dev-b.txt')}}}}
                c=Controller(f.root,f.config);self.addCleanup(c.budget.close);c.run()
                self.assertEqual(c.state['status'],'completed',c.state.get('reason'))
                self.assertEqual(len(c.state['candidates']),len(names))
                self.assertEqual(c.state['selection']['evaluation']['results']['dev'],len(names))
                self.assertTrue(c.state['selection']['delivery_validation']['valid'])
                self.assertTrue(Path(c.state['selection']['path']).is_file())
                self.assertEqual(c.budget.data['model_requests'],0)

    def test_stop_halts_evaluating_helper_and_resume_clears_stop_marker_without_sealing_ledger(self):
        from rsi_agent import director as director_mod
        f,c=self.fixture(); e,w=self.entry(f,c,'a')
        e.update(status='evaluating',evaluation={'pid':4242,'process_identity':'eval-id','backend':'native','host_source':'/host'})
        c.save()
        stopped=[]
        with patch.object(director_mod,'stop_owned',side_effect=lambda op,*a:stopped.append(op.get('pid'))), \
             patch.object(sys,'argv',['director.py','--run-dir',str(f.root),'--stop']):
            self.assertEqual(director_mod.main(),0)
        self.assertEqual(stopped,[4242])
        self.assertTrue((f.root/'STOP').is_file())
        resumed=Controller(f.root,resume=True);self.addCleanup(resumed.budget.close)
        self.assertFalse((f.root/'STOP').exists())
        self.assertEqual(resumed.state['status'],'running')

    def test_D_closeout_preserves_checkpoint_return_and_excludes_evaluating_workspace(self):
        f,c=self.fixture()
        ea,wa=self.entry(f,c,'a'); eb,wb=self.entry(f,c,'b')
        ckpt=f.result('a',5); ckpt.update(action='checkpoint',candidate={'path':str(wa/'solver.py')})
        write_json(f.root/'tasks/a/RETURN.json',ckpt)
        ea.update(status='pending',resume_pending=True,**{'return':ckpt})
        eb.update(status='evaluating',evaluation={'pid':1,'process_identity':'x','owner':'b:evaluation','folder':str(f.root/'eval-b')})
        with patch.object(c,'close_gpu_jobs',return_value=None) as close:
            c.enter_closeout()
        self.assertEqual(ea['return']['evaluation']['results']['dev'],5)
        self.assertEqual(read_json(f.root/'tasks/a/RETURN.json')['evaluation']['results']['dev'],5)
        self.assertTrue(ea['closeout_stopped'])
        close.assert_called_once_with('GPU_RESEARCH_CLOSEOUT.json',workspaces=[str(wa)])

    def test_independent_closeout_skips_denied_or_failed_instances_and_closes_gpu_jobs(self):
        f,c=self.fixture('I')
        ea,wa=self.entry(f,c,'a'); eb,wb=self.entry(f,c,'b')
        ea.update(status='budget_exhausted',**{'return':failure('a','allocation_deadline','budget_exhausted')})
        eb.update(status='failed',**{'return':failure('b','unrecoverable syntax crash','failed')})
        c.budget.denied_owners.add('b')
        with patch.object(c,'close_gpu_jobs',return_value=None) as close:
            c.independent_closeout()
        self.assertEqual(ea['status'],'pending')
        self.assertTrue(ea['delivery_only'])
        self.assertEqual(eb['status'],'failed')
        self.assertFalse(eb.get('delivery_only',False))
        close.assert_called_once_with('GPU_RESEARCH_CLOSEOUT.json',workspaces=[str(wa)])

    def test_candidate_startpoint_copies_workspace_code_and_ignores_host_symlinks(self):
        f,c=self.fixture()
        ea,wa=self.entry(f,c,'a')
        (wa/'solver.py').write_text('print("improved")')
        (wa/'control/JOB.json').write_text('{}')
        (wa/'artifacts/big.bin').write_bytes(b'123')
        data_target=f.base/'shared-data';data_target.mkdir()
        (wa/'data').symlink_to(data_target,target_is_directory=True)
        eval_cand=f.root/'evaluations/a-1/candidate';eval_cand.mkdir(parents=True)
        scored=eval_cand/'submission.csv';scored.write_text('id,y\n1,2\n')
        res=f.result('a',9)
        res['candidate']={'path':str(scored),'original_path':str(wa/'submission.csv')}
        ea.update(status='completed',**{'return':res})
        c.state['candidates'].append({'id':'a:1','task_id':'a','return':res,'followups':[]})
        tb=f.task('b'); tb['startpoint']=str(eval_cand)
        c.dispatch(tb)
        eb=c.state['tasks']['b']
        self.assertEqual(eb['inherited_candidate_id'],'a:1')
        self.assertEqual(Path(eb['source']).resolve(),wa.resolve())
        with patch.object(c,'start'):
            c.start_pending()
        wb=Path(eb['workspace'])
        self.assertEqual((wb/'solver.py').read_text(),'print("improved")')
        self.assertFalse((wb/'data').exists())
        self.assertFalse((wb/'artifacts/big.bin').exists())

    def test_recover_preserves_native_interruption_without_return_and_rejects_malformed_decision(self):
        f,c=self.fixture(); ea,wa=self.entry(f,c,'a')
        write_json(Path(ea['evidence'])/'EXIT.json',{'exit_code':1,'session_id':'sess-502',
            'native_error':{'message':'unexpected status 502 Bad Gateway'}})
        ea.update(status='running',pid=99999999,process_identity='dead')
        dir_work=f.root/'director/director-0';dir_work.mkdir(parents=True)
        dir_ev=f.root/'native/director-0';dir_ev.mkdir(parents=True)
        write_json(dir_ev/'EXIT.json',{'exit_code':0})
        write_json(dir_work/'DECISION.json',{'id':'bad','based_on_revision':c.state['revision'],
            'action':'dispatch','reason':'malformed','evidence_refs':[],'tasks':'not-a-list'})
        c.state['director']={'owner':'director-0','status':'running','pid':99999998,'process_identity':'dead',
            'output':str(dir_work/'DECISION.json'),'evidence':str(dir_ev),'feedback_revision':0,'phase':'research'}
        c.save()
        resumed=Controller(f.root,resume=True);self.addCleanup(resumed.budget.close)
        resumed.recover()
        self.assertEqual(resumed.state['tasks']['a']['status'],'pending')
        self.assertEqual(resumed.state['tasks']['a']['session'],'sess-502')
        self.assertEqual(resumed.state['tasks']['a']['return']['native_interruption'],'provider_transport')
        self.assertIn('tasks list',resumed.state['last_rejection']['reason'])

    def test_gpu_job_defaults_shared_workspace_inference_and_close_gpu_jobs_host_python(self):
        f,c=self.fixture()
        shared_local=f.base/'shared-mount';shared_local.mkdir()
        env_file=f.base/'host_env.json'
        write_json(env_file,{'RSI_GPU_REMOTE_POOLS':{'gpu52':{'host':'h52','base':'/remote','local_base':str(shared_local),'shared_workspace':True}}})
        c.config['budget']['gpu_seconds']=120
        c.config.setdefault('native',{}).update(threads=2,memory_gib=4,host_python='/custom/host/python',python='/inner/python',host_source='/host')
        c.config['mcp']={'host_environment_file':str(env_file),'binding':{'gpu_mib':8192,'gpu_seconds_budget':120,'gpu_job_threads_budget':24,'gpu_job_memory_gib_budget':192}}
        c.dispatch(f.task('g1'))
        eg=c.state['tasks']['g1']
        self.assertTrue(Path(eg['workspace']).is_relative_to(shared_local/'workspaces'))
        with patch.object(c,'start'):
            c.start_pending()
        job=read_json(Path(eg['workspace'])/'control/JOB.json')
        self.assertEqual(job['threads'],24)
        self.assertEqual(job['memory_gib'],192)
        self.assertIsNone(job['cpu_slot'])
        c.config['backend']='native'
        seen=[]
        def fake_run(argv,**kw):
            seen.append(argv)
            return SimpleNamespace(returncode=2,stderr='ssh failed')
        with patch('rsi_agent.director.subprocess.run',side_effect=fake_run):
            receipt=c.close_gpu_jobs('GPU_TEST.json',workspaces=[eg['workspace']])
        self.assertEqual(seen[0][0],'/custom/host/python')
        self.assertEqual(receipt['status'],'unknown')
        self.assertEqual(read_json(f.root/'control/GPU_TEST.json')['status'],'unknown')

    def test_fixed_deadline_finish_then_wait_enters_closeout_and_accepts_saved_checkpoint_path(self):
        f = fixtures.ControllerTests('test_final_selection_keeps_development_score_but_exports_qualified_delivery')
        f.setUp(); self.addCleanup(f.doCleanups)
        tid = 't-cpu-pkgfix-r3'
        task = f.task(tid)
        cand_path = str(f.root / 'tasks' / tid / 'workspace/solver.py')
        saved_ckpt_path = str(f.root / 'checkpoints/1/solver.py')
        f.config['budget']['deadline_epoch'] = time.time() + 2.2
        f.config.update(research_stop_policy='fixed-deadline', delivery_reserve_seconds=1,
                        closeout={'seconds': 1, 'model_requests': 4})
        f.config['simulation'] = {
            'tasks': {tid: {'output': f.result(tid, 81), 'delay_seconds': 0.05}},
            'decisions': {
                '0': {'output': {'id': 'd0-open', 'based_on_revision': 0, 'action': 'dispatch',
                                 'reason': 'Launch baseline repair line', 'evidence_refs': [], 'tasks': [task]}},
                '1': {'output': {'id': 'd1-bank', 'based_on_revision': 1, 'action': 'finish',
                                 'reason': 'Bank completed candidate during open research window',
                                 'evidence_refs': [f'tasks/{tid}/RETURN.json'],
                                 'candidate': {'task_id': tid, 'path': cand_path}}},
                '2': {'output': {'id': 'd2-wait-closeout', 'based_on_revision': 2, 'action': 'wait',
                                 'idle_rationale': 'Remaining research window is shorter than another run; wait for closeout',
                                 'reason': 'Hold idle until research deadline triggers closeout', 'evidence_refs': []}},
                '3': {'output': {'id': 'd3-closeout-lock', 'based_on_revision': 3, 'action': 'finish',
                                 'reason': 'Lock banked checkpoint selection in closeout',
                                 'evidence_refs': [saved_ckpt_path],
                                 'candidate': {'task_id': tid, 'path': saved_ckpt_path}}},
            },
        }
        c = Controller(f.root, f.config); self.addCleanup(c.budget.close)
        c.run()
        self.assertEqual(c.state['status'], 'completed', c.state.get('reason'))
        self.assertEqual(c.state['phase'], 'closeout')
        self.assertEqual(c.state['selection']['task_id'], tid)
        self.assertEqual(c.state['selection']['source'], str(Path(cand_path).resolve()))
        self.assertTrue(Path(c.state['selection']['path']).is_file())

    def test_choose_normalizes_archive_slug_and_candidate_id_and_rejects_unqualified_early_save(self):
        for supplied_tid in ('t-cpu-pkgfix-r3-1', 't-cpu-pkgfix-r3:1'):
            with self.subTest(supplied_tid=supplied_tid):
                f, c = self.fixture()
                tid = 't-cpu-pkgfix-r3'
                e, w = self.entry(f, c, tid)
                arch = f.root / 'candidates/t-cpu-pkgfix-r3-1'
                arch.mkdir(parents=True)
                dev = arch / 'candidate.csv'; dev.write_text('id,pred\n1,a\n')
                bundle = arch / 'delivery.zip'; bundle.write_bytes(b'qualified-zip')
                res = f.result(tid, 85)
                res.update(candidate={'path': str(dev), 'delivery_path': str(bundle), 'original_path': str(w / 'dev.csv')},
                           delivery_validation={'valid': True, 'candidate': str(bundle), 'receipt': 'r'})
                e.update(status='completed', **{'return': res})
                c.state['candidates'] = [{'id': 't-cpu-pkgfix-r3:1', 'task_id': tid, 'return': res, 'followups': []}]
                c.config['delivery_validation'] = {'metric': 'delivery_valid'}
                c.choose(supplied_tid, str(dev), final=False)
                self.assertEqual(c.state['saved_selection']['task_id'], tid)
                c.choose(supplied_tid, c.state['saved_selection']['path'], final=True)
                self.assertEqual(c.state['status'], 'completed')
                self.assertEqual(c.state['selection']['task_id'], tid)
                self.assertEqual(Path(c.state['selection']['path']).read_bytes(), b'qualified-zip')
        f, c = self.fixture()
        e, w = self.entry(f, c, 'unqualified')
        dev = w / 'dev.csv'; dev.write_text('1\n')
        res = f.result('unqualified', 90)
        res.update(candidate={'path': str(dev)}, delivery_validation={'valid': False, 'reason': 'missing test rows'})
        e.update(status='completed', **{'return': res})
        c.state['candidates'] = [{'id': 'unqualified:1', 'task_id': 'unqualified', 'return': res, 'followups': []}]
        c.config['delivery_validation'] = {'metric': 'delivery_valid'}
        with self.assertRaisesRegex(ValueError, 'no qualified delivery'):
            c.choose('unqualified', str(dev), final=False)
        self.assertIsNone(c.state.get('saved_selection'))
        with self.assertRaisesRegex(ValueError, 'available candidates: unqualified'):
            c.choose('wrong-id', str(w / 'missing.csv'), final=True)

    def test_saved_selection_promotes_to_completed_if_closeout_director_fails_or_deadline_expires(self):
        for mode in ('closeout_crash', 'deadline_expired'):
            with self.subTest(mode=mode):
                f = fixtures.ControllerTests('test_final_selection_keeps_development_score_but_exports_qualified_delivery')
                f.setUp(); self.addCleanup(f.doCleanups)
                tid = 't-banked'
                task = f.task(tid)
                f.config['budget']['deadline_epoch'] = time.time() + (2.2 if mode == 'closeout_crash' else 1.6)
                f.config.update(research_stop_policy='fixed-deadline',
                                delivery_reserve_seconds=1,
                                closeout={'seconds': 1, 'model_requests': 4})
                cand_path = str(f.root / 'tasks' / tid / 'workspace/solver.py')
                f.config['simulation'] = {
                    'tasks': {tid: {'output': f.result(tid, 77), 'delay_seconds': 0.02}},
                    'decisions': {
                        '0': {'output': {'id': 'd0', 'based_on_revision': 0, 'action': 'dispatch',
                                         'reason': 'open', 'evidence_refs': [], 'tasks': [task]}},
                        '1': {'output': {'id': 'd1', 'based_on_revision': 1, 'action': 'finish',
                                         'reason': 'bank', 'evidence_refs': [],
                                         'candidate': {'task_id': tid, 'path': cand_path}}},
                        '2': {'output': {'id': 'd2', 'based_on_revision': 2, 'action': 'wait',
                                         'idle_rationale': 'wait closeout', 'reason': 'wait', 'evidence_refs': []}},
                        '3': ({'exit_code': 1, 'omit_output': True} if mode == 'closeout_crash'
                              else {'delay_seconds': 3.0, 'omit_output': True}),
                    },
                }
                c = Controller(f.root, f.config); self.addCleanup(c.budget.close)
                c.run()
                self.assertEqual(c.state['status'], 'completed', c.state.get('reason'))
                self.assertEqual(c.state['selection']['task_id'], tid)
                self.assertEqual(read_json(f.root / 'RESULT.json')['status'], 'completed')

    def test_director_exposes_only_cli_contract_without_host_internal_imports(self):
        from rsi_agent import director as director_mod
        from rsi_agent import director_native

        self.assertFalse(hasattr(director_native, 'host_api'))
        self.assertFalse(hasattr(director_mod, 'HOST_FILES'))

    @unittest.skipUnless(HOST, 'Explicit Host needed for implementation-snapshot CLI integration')
    def test_host_implementation_snapshot_verification_detects_tampering(self):
        f = fixtures.ControllerTests('test_final_selection_keeps_development_score_but_exports_qualified_delivery')
        f.setUp(); self.addCleanup(f.doCleanups)
        score = "import json,sys;json.dump({'valid':True,'dev':1},open(sys.argv[1],'w'))"
        f.config.update(
            native={'host_source': HOST, 'host_python': sys.executable},
            evaluation={'metric': 'dev', 'mode': 'max', 'command': [sys.executable, '-c', score, '{output}']},
        )
        c = Controller(f.root, f.config)
        self.addCleanup(c.budget.close)
        manifest = f.root / 'implementation/HOST_IMPLEMENTATION.json'
        self.assertTrue(manifest.is_file())
        self.assertEqual(read_json(manifest)['scope'], 'evaluation')
        c.check_implementation()
        frozen = f.root / 'implementation/host_candidate_evaluation.py'
        frozen.write_text('# tampered evaluation implementation\n')
        with self.assertRaisesRegex(ValueError, 'Host implementation changed'):
            c.check_implementation()

    def test_workspace_copy_preserves_internal_relative_symlinks_but_rejects_escapes(self):
        import os, tempfile
        from rsi_agent.director import snapshot
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / 'parent_ws'
            (src / 'work/repo/tests/certs/expired').mkdir(parents=True)
            (src / 'work/repo/tests/certs/expired/ca').write_text('cert')
            (src / 'work/repo/tests/certs/valid').mkdir(parents=True)
            os.symlink('../expired/ca', src / 'work/repo/tests/certs/valid/ca')
            # Internal relative symlink succeeds on workspace_copy=True
            dst = root / 'child_ws'
            snapshot(src, dst, workspace_copy=True)
            copied_link = dst / 'work/repo/tests/certs/valid/ca'
            self.assertTrue(copied_link.is_symlink())
            self.assertEqual(os.readlink(copied_link), '../expired/ca')
            self.assertEqual(copied_link.read_text(), 'cert')
            # Non-workspace snapshot input still rejects all symlinks
            with self.assertRaisesRegex(ValueError, 'Put data/model symlinks'):
                snapshot(src, root / 'snap_dst', workspace_copy=False)
            # Escaping relative symlink on workspace_copy=True is still rejected
            outside = root / 'secret.txt'
            outside.write_text('nope')
            os.symlink('../secret.txt', src / 'escape_link')
            with self.assertRaisesRegex(ValueError, 'Put data/model symlinks'):
                snapshot(src, root / 'child_escape', workspace_copy=True)

    def test_noop_checkpoint_streak_stops_requeue_and_avoids_superseding_running_director(self):
        f, c = self.fixture()
        c.config['max_executors'] = 2
        e, w = self.entry(f, c, 't1')
        pred = w / 'pred.csv'
        pred.write_text('id,y\n1,0.5\n')

        def _ckpt(inv):
            e['native_invocations'] = inv
            res = f.result('t1')
            res.update(
                action='checkpoint',
                status='completed',
                candidate={'path': str(pred)},
                evaluation={'config': {}, 'results': {'dev': 0.80}},
            )
            return res

        # inv=1: initial checkpoint -> requeues normally and bumps revision
        rev0 = c.state['revision']
        c.state['director'] = {
            'owner': 'director-0', 'status': 'running', 'feedback_revision': rev0,
            'phase': 'research', 'deadline_epoch': time.time() + 300,
        }
        c.finish_return('t1', e, _ckpt(1))
        self.assertEqual(e['status'], 'pending')
        self.assertEqual(e.get('consecutive_noop_streak'), 0)
        self.assertEqual(c.state['revision'], rev0 + 1)

        # inv=2: duplicate NO-OP checkpoint while Director is running -> defers wake instead of superseding
        rev1 = c.state['revision']
        c.state['director'] = {
            'owner': 'director-1', 'status': 'running', 'feedback_revision': rev1,
            'phase': 'research', 'deadline_epoch': time.time() + 300,
        }
        c.finish_return('t1', e, _ckpt(2))
        self.assertEqual(e['status'], 'pending')
        self.assertEqual(e.get('consecutive_noop_streak'), 1)
        self.assertEqual(c.state['revision'], rev1)
        self.assertTrue(c.state.get('deferred_director_wake'))

        # inv=3: hits default max_noop_checkpoint_requeues=2 -> stops requeue cleanly without stop_requested
        c.finish_return('t1', e, _ckpt(3))
        self.assertEqual(e['status'], 'completed')
        self.assertFalse(e.get('resume_pending'))
        self.assertFalse(e.get('stop_requested'))
        self.assertEqual(c.state['revision'], rev1 + 1)
        ev_names = [json.loads(line)['type'] for line in (f.root / 'events.jsonl').read_text().splitlines() if line.strip()]
        self.assertIn('task.noop_requeue_stopped', ev_names)

    def test_delivery_only_wrap_up_checkpoint_terminates_without_requeue(self):
        f, c = self.fixture()
        e, w = self.entry(f, c, 't_wrap')
        pred = w / 'pred.csv'
        pred.write_text('id,y\n1,0.5\n')
        e['delivery_only'] = True
        c.state['phase'] = 'research'
        res = f.result('t_wrap')
        res.update(action='checkpoint', status='completed', candidate={'path': str(pred)})
        c.finish_return('t_wrap', e, res)
        self.assertEqual(e['status'], 'completed')
        self.assertFalse(e.get('resume_pending'))

        # Transport interruption during delivery_only must still requeue for recovery
        e2, w2 = self.entry(f, c, 't_wrap_retry')
        e2['delivery_only'] = True
        write_json(Path(e2['evidence']) / 'EXIT.json', {'exit_code': 1, 'session_id': 'sess-wrap'})
        res2 = failure('t_wrap_retry', 'transport drop', 'failed')
        res2['native_interruption'] = 'provider_transport'
        c.finish_return('t_wrap_retry', e2, res2)
        self.assertEqual(e2['status'], 'pending')
        self.assertTrue(e2.get('resume_pending'))

    def test_start_director_pre_launch_failure_runs_finally_cleanup_without_keyerror(self):
        f, c = self.fixture()
        c.state['revision'] = 1
        c.state['last_director_revision'] = -1
        with patch.object(c, 'start', side_effect=ValueError('Existing task MCP binding differs; do not extend or replace it')), \
             patch.object(c, 'close_gpu_jobs', return_value=None) as mock_gpu, \
             patch.object(c.budget, 'close') as mock_close:
            c.run()
        self.assertEqual(c.state['status'], 'failed')
        self.assertEqual(c.state['director'].get('status'), 'starting')
        self.assertEqual(c.state['director'].get('owner'), 'director-0')
        mock_gpu.assert_called_once_with('GPU_SHUTDOWN.json')
        mock_close.assert_called_once()

        # Persisted STATE.json with starting or status-less director must recover cleanly on resume
        state_path = f.root / 'STATE.json'
        st = read_json(state_path)
        st['status'] = 'running'
        st['director'] = {'owner': 'director-0', 'status': 'starting'}
        write_json(state_path, st)
        c2 = Controller(f.root, resume=True)
        self.addCleanup(c2.budget.close)
        c2.recover()
        self.assertEqual(c2.state['director']['status'], 'interrupted')
        self.assertEqual(c2.state['last_director_revision'], -1)

        st['director'] = {'owner': 'director-0'}
        write_json(state_path, st)
        c3 = Controller(f.root, resume=True)
        self.addCleanup(c3.budget.close)
        c3.recover()


if __name__ == '__main__':
    unittest.main()
