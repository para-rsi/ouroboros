"""The observed HTTP400 can recover once without resetting a study or its session."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import unittest
import test_kaggle_auto_bridge as original


NATIVE = '''#!/usr/bin/env python3
import json,os,sys,time
from pathlib import Path
w=Path.cwd();e=w/'.engine';mode=(w/'mode').read_text()
path=e/'calls.jsonl'
with path.open('a') as f:f.write(json.dumps({'argv':sys.argv[1:],'cap':os.environ.get('CLAUDE_CODE_MAX_OUTPUT_TOKENS')})+'\\n')
n=len(path.read_text().splitlines())
version='fixture-2' if mode=='version-change' and n>1 else 'fixture-1'
print(json.dumps({'type':'system','subtype':'init','claude_code_version':version}),flush=True)
(w/'candidate.csv').write_text('id,y\\n1,2\\n')
(e/'solver-result.json').write_text(json.dumps({'status':'completed','candidate':{'type':'file','path':'candidate.csv','validation':{'fixture':'synthetic transport recovery'}}}))
if mode=='hold' and n==2:
 while True:time.sleep(.1)
error=mode in ('repeat','auth') or n==1
if error:
 status=401 if mode=='auth' else 400
 prefix='invalid_api_key ' if mode=='auth' else ''
 print(json.dumps({'type':'result','is_error':True,'api_error_status':status,'result':prefix+'The parameter `max_tokens` specified in the request are not valid: integer above maximum value, expected a value <= 4096, but got 32000 instead.'}),flush=True)
 raise SystemExit(1)
assert os.environ['CLAUDE_CODE_MAX_OUTPUT_TOKENS']=='4096'
print(json.dumps({'type':'result','is_error':False,'usage':{'input_tokens':4,'output_tokens':2}}),flush=True)
'''


class OutputTokenRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.f = original.BridgeTest('test_native_artifact_contract')
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.fake.write_text(NATIVE)
        (self.f.work/'mode').write_text('recover')

    def calls(self):
        return [json.loads(x) for x in (self.f.work/'.engine/calls.jsonl').read_text().splitlines()]

    def test_same_session_candidate_and_deadline_survive_one_provider_rejection(self):
        self.assertEqual(self.f.invoke(), 0)
        calls=self.calls();self.assertEqual(len(calls),2)
        sid=calls[0]['argv'][calls[0]['argv'].index('--session-id')+1]
        self.assertEqual(calls[1]['argv'][calls[1]['argv'].index('--resume')+1],sid)
        self.assertEqual(calls[1]['cap'],'4096')
        cp=json.loads((self.f.work/'.engine/checkpoint.json').read_text())
        self.assertEqual(cp['native_invocations'],2)
        self.assertEqual(cp['output_token_recovery']['requested'],32000)
        self.assertEqual(cp['native_version'],'fixture-1')
        self.assertEqual(json.loads((self.f.work/'.engine/task.json').read_text()),self.f.payload)
        self.assertEqual(self.f.result_json()['status'],'completed')
        self.assertIn('candidate',self.f.result_json())

    def test_second_rejection_is_terminal_and_retains_the_candidate(self):
        (self.f.work/'mode').write_text('repeat')
        self.assertEqual(self.f.invoke(),1)
        self.assertEqual(len(self.calls()),2)
        self.assertEqual(self.f.result_json()['error']['code'],'PROVIDER_REQUEST_FAILED')
        self.assertIn('candidate',self.f.result_json())

    def test_authentication_error_never_triggers_token_recovery(self):
        (self.f.work/'mode').write_text('auth')
        self.assertEqual(self.f.invoke(),1)
        self.assertEqual(len(self.calls()),1)
        self.assertEqual(self.f.result_json()['error']['code'],'AUTHENTICATION_FAILED')
        self.assertFalse((self.f.work/'.engine/output-token-recovery.json').exists())

    def test_version_cannot_change_during_recovery(self):
        (self.f.work/'mode').write_text('version-change')
        self.assertEqual(self.f.invoke(),1)
        self.assertEqual(self.f.result_json()['error']['code'],'HARNESS_VERSION_CHANGED')

    def test_explicit_task_limit_is_used_instead_of_inherited_global_settings(self):
        self.f.payload['task']['cc_model_options']={'maxTokens':16384}
        self.f.task.write_text(json.dumps(self.f.payload))
        self.f.env['CLAUDE_CODE_MAX_OUTPUT_TOKENS']='999999'
        self.assertEqual(self.f.invoke(),0)
        self.assertEqual([x['cap'] for x in self.calls()],['16384','4096'])

    def test_default_research_cap_is_8192_instead_of_global_settings(self):
        self.f.env['CLAUDE_CODE_MAX_OUTPUT_TOKENS']='999999'
        self.assertEqual(self.f.invoke(),0)
        self.assertEqual([x['cap'] for x in self.calls()],['8192','4096'])

    def test_invalid_task_cap_does_not_start_a_model(self):
        self.f.payload['task']['cc_model_options']={'maxTokens':True}
        self.f.task.write_text(json.dumps(self.f.payload))
        self.assertEqual(self.f.invoke(),1)
        self.assertFalse((self.f.work/'.engine/calls.jsonl').exists())

    def test_recovered_limit_is_retained_across_an_outer_resume(self):
        (self.f.work/'mode').write_text('hold')
        proc=subprocess.Popen(self.f.command,env=self.f.env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        self.addCleanup(lambda:proc.kill() if proc.poll() is None else None)
        until=time.time()+5
        while time.time()<until:
            p=self.f.work/'.engine/calls.jsonl'
            if p.exists():
                recorded=p.read_text()
                if recorded.endswith('\n') and len(recorded.splitlines())==2:break
            time.sleep(.02)
        self.assertEqual(len(self.calls()),2)
        proc.send_signal(signal.SIGTERM);proc.wait(timeout=3)
        self.assertEqual(self.f.invoke(resume=True),0)
        self.assertEqual(self.calls()[-1]['cap'],'4096')
        self.assertEqual(len(self.calls()),3)


if __name__=='__main__':unittest.main()
