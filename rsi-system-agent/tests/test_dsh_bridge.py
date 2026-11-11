import contextlib,io,json,os,subprocess,sys,tempfile,time,unittest
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch
from rsi_agent import bridge,dsh_bridge
ROOT=Path(__file__).resolve().parents[1]

FAKE=r'''import json,os,sys,time
from pathlib import Path
if '--version' in sys.argv:
 print('0.2.1-rc.5');raise SystemExit(0)
w=Path.cwd();task=json.loads((w/'.engine/task.json').read_text());mode=task.get('task',{}).get('fixture_mode')
assert '--profile' in sys.argv and sys.argv[sys.argv.index('--profile')+1]=='headless'
assert '--bare' not in sys.argv and '--setting-sources' not in sys.argv
assert not any(k.startswith('ANTHROPIC_') for k in os.environ)
assert str(w/'.engine/dsh-home')==os.environ['DSH_HOME']
prompt=sys.stdin.read();assert 'DeepSeek Harness' in prompt
(w/'received-prompt.txt').write_text(prompt)
p=w/'launch-count';n=int(p.read_text())+1 if p.exists() else 1;p.write_text(str(n))
if mode=='timeout':time.sleep(5)
if mode=='no-session':raise SystemExit(1)
sid='session-native-test'
if '--session-id' in sys.argv:assert sys.argv[sys.argv.index('--session-id')+1]==sid
elif n>1:raise AssertionError('resume must not create another fresh session')
print(json.dumps({'type':'session','sessionId':sid}),flush=True)
assert (w/'.engine/frozen/skills/rsi-agent/SKILL.md').is_file()
print(json.dumps({'type':'tool_call','tool':'read','callId':'one','input':{'path':'.engine/frozen/skills/rsi-agent/SKILL.md'}}),flush=True)
(w/'candidate.csv').write_text('id,target\n1,0\n')
(w/'EXPERIMENTS.jsonl').write_text(json.dumps({'schema_version':1,'experiment_id':'synthetic','status':'completed','hypothesis':'fixture','change':'fixture','metrics':None,'decision':'fixture','artifacts':['candidate.csv']})+'\n')
state={'status':'running' if mode=='resume' and n==1 else 'completed','candidate':{'path':'candidate.csv','validation':{'fixture':'synthetic'}}}
(w/'.engine/solver-result.json').write_text(json.dumps(state))
print(json.dumps({'type':'status','phase':'step_end','usage':{'inputTokens':2,'outputTokens':1}}),flush=True)
if mode=='resume' and n==1:raise SystemExit(1)
print(json.dumps({'type':'status','phase':'turn_end','reason':{'kind':'completed'}}),flush=True)
print(json.dumps({'type':'final','text':'done'}),flush=True)
'''

class DshBridgeTests(unittest.TestCase):
 def prepare(self,root,mode=None,seconds=20,memory=None):
  work=root/'work';work.mkdir();program=root/'fake-dsh.py';program.write_text(FAKE);command=[sys.executable,str(program)]
  config=bridge.load_config(ROOT/'skills-config.json');sid=bridge.fingerprint(bridge.skills_catalog(source=config['library_path']));fid=dsh_bridge.implementation_identity()
  task={'engine_protocol_version':1,'run_id':'synthetic','commit_id':'synthetic','kaggle_url':'https://www.kaggle.com/competitions/synthetic','strategy_version':dsh_bridge.strategy_version(sid,fid,command,dsh_bridge.DSH_VERSION),'model':{'name':'deepseek-fixture','base_url':'http://127.0.0.1:9','protocol':'anthropic-messages','api_key_env':'KAGGLE_AUTO_API_KEY'},'deadline_at':datetime.fromtimestamp(time.time()+seconds,timezone.utc).isoformat(),'budget':{'max_seconds':seconds},'task':{'fixture_mode':mode}}
  if memory:task['task']['research_memory']=memory
  path=root/'task.json';path.write_text(json.dumps(task));return work,path,command,sid,fid
 def invoke(self,root,values,resume=False):
  work,path,command,sid,fid=values
  with patch.dict(os.environ,{'KAGGLE_AUTO_API_KEY':'SYNTHETIC_SECRET','KAGGLE_AUTO_RESUME':str(int(resume))}),contextlib.redirect_stdout(io.StringIO()):
   return dsh_bridge.run(path,root/'result.json',work,command,dsh_bridge.DSH_VERSION,sid,fid,ROOT/'skills-config.json')
 def test_actual_adapter_launches_native_dsh_and_collects_candidate(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);values=self.prepare(root);self.assertEqual(self.invoke(root,values),0)
   result=json.loads((root/'result.json').read_text());self.assertEqual(result['status'],'completed')
   checkpoint=json.loads((values[0]/'.engine/checkpoint.json').read_text());self.assertEqual(checkpoint['session_id'],'session-native-test')
   prompt=(values[0]/'received-prompt.txt').read_text();self.assertIn('rsi-kaggle-ops',prompt);self.assertNotIn('rsi-tabular-modeling',prompt)
   self.assertEqual(sorted(p.parent.name for p in (values[0]/'.engine/frozen').rglob('SKILL.md')),['rsi-agent','rsi-kaggle-ops'])
   manifest=json.loads((values[0]/'manifest.json').read_text());self.assertEqual(manifest['paths']['native_trace'],'.engine/dsh.jsonl');self.assertEqual(manifest['versions']['harness'],'dsh')
 def test_completed_resume_never_restarts_the_native_process(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);values=self.prepare(root);self.invoke(root,values);self.assertEqual(self.invoke(root,values,True),0)
   self.assertEqual((values[0]/'launch-count').read_text(),'1')
 def test_interrupted_resume_uses_the_opaque_original_session(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);values=self.prepare(root,'resume');self.assertEqual(self.invoke(root,values),1)
   original=json.loads(values[1].read_text())['deadline_at'];self.assertEqual(self.invoke(root,values,True),0)
   self.assertEqual(json.loads(values[1].read_text())['deadline_at'],original);self.assertEqual((values[0]/'launch-count').read_text(),'2')
 def test_ambiguous_start_does_not_open_a_second_conversation(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);v=self.prepare(root,'no-session');self.assertEqual(self.invoke(root,v),1);self.assertEqual(self.invoke(root,v,True),1)
   self.assertEqual((v[0]/'launch-count').read_text(),'1')
 def test_native_process_obeys_original_deadline(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);v=self.prepare(root,'timeout',seconds=.8);start=time.time();self.assertEqual(self.invoke(root,v),1)
   self.assertLess(time.time()-start,3);self.assertEqual(json.loads((root/'result.json').read_text())['error']['code'],'DEADLINE_REACHED')
 def test_explicit_memory_view_is_frozen_without_old_history(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);m=root/'memory';m.mkdir();(m/'INDEX.md').write_text('# Synthetic researcher memory\n[C01](C01.md)\n');(m/'C01.md').write_text('Synthetic conditional fixture only.')
   v=self.prepare(root,memory={'path':str(m),'version':'m-fixture'});self.assertEqual(self.invoke(root,v),0)
   cp=json.loads((v[0]/'.engine/checkpoint.json').read_text());self.assertEqual(cp['versions']['M'],'m-fixture');self.assertIn('memory/C01.md',cp['files'])
 def test_current_dsh_descriptor_is_generated_without_launching_a_model(self):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'engine.json';r=subprocess.run([sys.executable,'-m','rsi_agent.dsh_bridge','--write-engine-config',str(path)],capture_output=True,text=True)
   self.assertEqual(r.returncode,0,r.stderr);x=json.loads(path.read_text());self.assertIn('rsi_agent.dsh_bridge',x['command']);self.assertEqual(x['protocols'],['anthropic-messages'])
 def test_model_and_mcp_configuration_contain_references_not_secrets(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'patch.yml';task={'model':{'name':'deepseek-fixture','base_url':'https://provider.example'},'task':{'mcp_servers':[{'serverName':'research','transport':'stdio','command':'python','args':['server.py']}]}}
   dsh_bridge.write_profile_patch(p,task,Path(d));rows=json.loads(p.read_text());self.assertEqual(rows[1]['config']['apiKeyEnv'],'KAGGLE_AUTO_API_KEY');self.assertTrue(rows[2]['insert'][0]['config']['failOnStartupError'])

if __name__=='__main__':unittest.main()
