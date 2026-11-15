"""Failure transitions from the real D run; no research model/GPU calls."""
import json
import os
import subprocess
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_director as fixtures
from rsi_agent.bridge import read_json, write_json
from rsi_agent.director import Controller, failure

HOST = os.environ.get('RSI_TEST_HOST_SOURCE', '')


class DirectorRegressionTests(unittest.TestCase):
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
