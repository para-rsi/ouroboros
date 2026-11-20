"""Real bridge + simulated native client, no model/platform calls."""
from pathlib import Path
from datetime import datetime, timezone
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT
RUN = ROOT / 'deployment/run.py'
spec = importlib.util.spec_from_file_location('closeout_bridge_fixture', SOURCE / 'tests/test_kaggle_auto_bridge.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class DefaultDeploymentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work = self.root / 'work'
        self.work.mkdir()
        fake = self.root / 'native'
        fake.write_text(fixture.FAKE)
        fake.chmod(0o755)
        engine = {'name':'rsi-agent', 'strategy_version':fixture.bridge.STRATEGY,
                  'command':[sys.executable, '-I', str(fixture.BRIDGE), '--claude', str(fake)]}
        self.profile = self.root / 'CURRENT.json'
        for name, obj in [('ENGINE.json',engine), ('ENV.json',{}), ('REGISTRY.json',{}),
                          ('CURRENT.json',{'engine_descriptor':str(self.root/'ENGINE.json'),
                           'runtime_environment':str(self.root/'ENV.json'),
                           'resource_registry':str(self.root/'REGISTRY.json')})]:
            (self.root / name).write_text(json.dumps(obj))
        self.task = self.root / 'TASK.json'
        self.result = self.root / 'RESULT.json'
        self.payload = {'engine_protocol_version':1, 'run_id':'default-entry-fixture',
            'commit_id':'local-fixture', 'strategy_version':engine['strategy_version'],
            'kaggle_url':'synthetic-only', 'task':{},
            'model':{'name':'synthetic-model','protocol':'anthropic-messages',
                     'base_url':'http://127.0.0.1:9','api_key_env':'KAGGLE_AUTO_API_KEY'},
            'deadline_at':datetime.fromtimestamp(time.time()+30,timezone.utc).isoformat(),
            'budget':{'time_limit_seconds':30,'max_model_cost_usd':1}}
        self.task.write_text(json.dumps(self.payload))
        self.env = dict(os.environ, KAGGLE_AUTO_API_KEY='synthetic-run-key')
        (self.work/'mode').write_text('complete')

    def invoke(self, resume=False):
        args = [sys.executable, str(RUN), '--deployment', str(self.profile),
                '--task', str(self.task), '--result', str(self.result),
                '--workspace', str(self.work)] + (['--resume'] if resume else [])
        return subprocess.run(args, env=self.env, capture_output=True, timeout=12)

    def test_selected_default_calls_real_bridge_and_closes_running_handoff(self):
        (self.work/'mode').write_text('handoff-once')
        result = self.invoke()
        self.assertEqual(result.returncode,0,result.stderr.decode())
        self.assertEqual(json.loads(self.result.read_text())['status'],'completed')
        self.assertEqual(len((self.work/'.engine/calls.jsonl').read_text().splitlines()),2)
        self.assertTrue((self.work/'.deployment/BOUND.json').is_file())

    def test_transport_recovery_keeps_original_session_and_clock(self):
        (self.work/'mode').write_text('transport-once')
        result = self.invoke()
        self.assertEqual(result.returncode,0,result.stderr.decode())
        attempts = json.loads((self.work/'.deployment/ATTEMPTS.json').read_text())
        self.assertEqual([a['exit_code'] for a in attempts],[75,0])
        self.assertTrue(all(a['original_deadline_at']==self.payload['deadline_at'] for a in attempts))
        cp=json.loads((self.work/'.engine/checkpoint.json').read_text())
        calls=[json.loads(l) for l in (self.work/'.engine/calls.jsonl').read_text().splitlines()]
        self.assertEqual(calls[1][calls[1].index('--resume')+1],cp['session_id'])
        observed=json.loads((self.work/'.deployment/RESUME_JOB_STATUS.json').read_text())
        self.assertEqual(observed['jobs'],[])

    def test_resume_does_not_load_replaced_current_profile(self):
        launcher=self.root/'frozen-launcher.py'
        launcher.write_bytes(RUN.read_bytes())
        profile=json.loads(self.profile.read_text());profile['launcher']=str(launcher)
        self.profile.write_text(json.dumps(profile))
        (self.work/'mode').write_text('handoff-stuck')
        self.assertEqual(self.invoke().returncode,1)
        self.assertEqual(json.loads(self.result.read_text())['error']['code'],'INCOMPLETE_HANDOFF')
        self.profile.write_text(json.dumps({'engine_descriptor':'/missing/new-engine'}))
        (self.work/'mode').write_text('complete')
        self.assertEqual(self.invoke(resume=True).returncode,0)
        self.assertEqual(json.loads(self.result.read_text())['status'],'completed')

    def test_default_frontdoor_preserves_profile_when_redirecting_to_version(self):
        front=self.root/'frontdoor';front.mkdir()
        version=self.root/'version';version.mkdir()
        entry=front/'run.py';entry.write_bytes(RUN.read_bytes())
        launcher=version/'run.py';launcher.write_bytes(RUN.read_bytes())
        profile=json.loads(self.profile.read_text());profile['launcher']=str(launcher)
        (front/'CURRENT.json').write_text(json.dumps(profile))
        # No CURRENT exists next to the versioned script, and no explicit
        # --deployment is supplied by the caller. Keep the original selection.
        p=subprocess.run([sys.executable,str(entry),'--task',str(self.task),
                          '--result',str(self.result),'--workspace',str(self.work)],
                         env=self.env,capture_output=True,timeout=12)
        self.assertEqual(p.returncode,0,p.stderr.decode())
        self.assertEqual(json.loads(self.result.read_text())['status'],'completed')

    def test_tree_selection_is_pinned_and_results_are_registered(self):
        profile=json.loads(self.profile.read_text())
        profile['organizer_entry']=str(ROOT/'deployment/research-tree/organize.py')
        self.profile.write_text(json.dumps(profile))
        memory=self.root/'memory';memory.mkdir();(memory/'INDEX.md').write_text('# Original tree\n')
        tree=self.root/'tree';tree.mkdir()
        current={'path':str(memory),'competition':'synthetic-tree','version':'v1','revision':1}
        (tree/'CURRENT.json').write_text(json.dumps(current))
        self.payload['task']['research_tree']={'mode':'reuse','competition':'synthetic-tree','tree_dir':str(tree)}
        self.task.write_text(json.dumps(self.payload))
        (self.work/'mode').write_text('handoff-stuck')
        result=self.invoke()
        self.assertEqual(result.returncode,1,result.stderr.decode())
        self.assertTrue((self.work/'.tree/RETURN_MATERIALS.json').is_file())
        current['version']='v2';(tree/'CURRENT.json').write_text(json.dumps(current))
        (self.work/'mode').write_text('complete')
        result=self.invoke(resume=True)
        self.assertEqual(result.returncode,0,result.stderr.decode())
        cp=json.loads((self.work/'.engine/checkpoint.json').read_text())
        self.assertEqual(cp['versions']['M'],'v1')
        prepared=json.loads((self.work/'.deployment/DERIVED_TASK.json').read_text())
        self.assertEqual(prepared['task']['research_memory']['version'],'v1')

    def test_expired_task_does_not_start_native_client(self):
        self.payload['deadline_at']='2000-01-01T00:00:00+00:00'
        self.task.write_text(json.dumps(self.payload))
        self.assertEqual(self.invoke().returncode,1)
        self.assertFalse((self.work/'.engine/calls.jsonl').exists())
        self.assertEqual(json.loads(self.result.read_text())['error']['code'],'DEADLINE_REACHED')

    def test_submission_slots_are_not_enabled_by_default_entry(self):
        self.payload['task']['authorized_final']=1
        self.task.write_text(json.dumps(self.payload))
        self.assertEqual(self.invoke().returncode,1)
        self.assertFalse((self.work/'.engine/calls.jsonl').exists())

    def gpu_stub(self, ok=True):
        host=self.root/'host';(host/'.venv/bin').mkdir(parents=True)
        (host/'.venv/bin/python').symlink_to(sys.executable)
        (host/'rsi-host').write_text(
            'import argparse,json,sys,time\nfrom pathlib import Path\n'
            'assert sys.argv[1]=="gpu-job-status"\n'
            'ap=argparse.ArgumentParser()\n'
            'ap.add_argument("--rows-json",required=True);ap.add_argument("--workspace",required=True);ap.add_argument("--output")\n'
            'a=ap.parse_args(sys.argv[2:])\n'
            'rows=json.loads(Path(a.rows_json).read_text());ws=Path(a.workspace);out=[]\n'
            'for row in rows:\n'
            ' cmd={"op":"status","name":row["job_id"]}\n'
            ' (ws/"queried-job.json").write_text(json.dumps(cmd))\n'
            ' if not '+repr(ok)+': raise SystemExit(1)\n'
            ' out.append({"job_id":row["job_id"],"status":{"ok":True,"ActiveState":"active"}})\n'
            'payload={"checked_epoch":time.time(),"jobs":out}\n'
            'if a.output: Path(a.output).write_text(json.dumps(payload))\n'
            'print(json.dumps(payload))\n')
        profile=json.loads(self.profile.read_text());profile['host_source']=str(host)
        self.profile.write_text(json.dumps(profile))
        ledger={'reservations':{'own':{'job_id':'own','resource_owner':self.payload['run_id'],
            'active':True,'index':1,'mib':1000,'deadline_epoch':time.time()+30},
            'other':{'job_id':'other','resource_owner':'someone-else','active':True}}}
        (self.root/'LEDGER.json').write_text(json.dumps(ledger))
        (self.root/'REGISTRY.json').write_text(json.dumps({'gpu_ledger':str(self.root/'LEDGER.json')}))
        (self.root/'ENV.json').write_text(json.dumps({
            'RSI_GPU_REMOTE_HOST':'synthetic','RSI_GPU_LOGIN_USER':'synthetic',
            'RSI_REMOTE_BASE':str(self.root)}))

    def test_recovery_observes_only_own_job_without_restarting_it(self):
        self.gpu_stub()
        (self.work/'mode').write_text('transport-once')
        result=self.invoke()
        self.assertEqual(result.returncode,0,result.stderr.decode())
        self.assertEqual(json.loads((self.work/'queried-job.json').read_text()),
                         {'op':'status','name':'own'})
        observed=json.loads((self.work/'.deployment/RESUME_JOB_STATUS.json').read_text())
        self.assertEqual([r['job_id'] for r in observed['jobs']],['own'])

    def test_unavailable_job_status_prevents_automatic_resume(self):
        self.gpu_stub(ok=False)
        (self.work/'mode').write_text('transport-once')
        self.assertEqual(self.invoke().returncode,1)
        self.assertEqual(len((self.work/'.engine/calls.jsonl').read_text().splitlines()),1)
        self.assertEqual(json.loads(self.result.read_text())['error']['code'],
                         'PROVIDER_TRANSPORT_INTERRUPTED')


if __name__ == '__main__':
    unittest.main()
