import contextlib,importlib.util,io,json,os,subprocess,sys,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'control/baseline-completion-20261026')]
import runner,code_notebooks

def module(relative,name):
 spec=importlib.util.spec_from_file_location(name,ROOT/relative);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def put(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

class ReleaseDeploymentTests(unittest.TestCase):
 def test_worker_launch_uses_this_host_interpreter(self):
  with patch.object(runner.subprocess,'Popen',return_value=Mock(pid=1)) as start:
   runner.start_support_worker(Path('/owned/work'),None)
  self.assertEqual(start.call_args.args[0][0],sys.executable)
 def test_discussion_delegate_honors_its_sdk_interpreter(self):
  m=module('control/kaggle19-baseline-20261024/kaggle_read.py','release_discussion')
  with patch.dict(os.environ,{'RSI_KAGGLE_CODE_PYTHON':'/owned/sdk/python'}),patch.object(m.subprocess,'run',return_value=SimpleNamespace(stdout='{"status":"ok"}',stderr='',returncode=0)) as read:
   m.discussion_list('competition')
  self.assertEqual(read.call_args.args[0][0],'/owned/sdk/python')
 def test_optional_remote_configuration_does_not_hide_local_gpus(self):
  m=module('control/kaggle19-baseline-20261024/gpu_sched.py','release_local_scan')
  def scan(host):
   if host==m.REMOTE_LABEL:raise RuntimeError('remote not configured')
   return [{'host':'gpu16','index':0}]
  with patch.object(m,'SCAN_HOSTS',('gpu16',m.REMOTE_LABEL)),patch.object(m,'_nvidia',side_effect=scan):rows=m.scan()
  self.assertEqual(rows[0]['host'],'gpu16');self.assertIn('error',rows[1])
 def test_native_readonly_view_accepts_prepared_workspace_without_optional_packages(self):
  m=module('remote-runtime/native_codex.py','release_native_paths')
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);ws=p/'workspace'
   for n in ('control','.agents','data','artifacts/deps'):(ws/n).mkdir(parents=True,exist_ok=True)
   spec={'workspace':str(ws),'common_runtime':str(p/'runtime')}
   paths=m.readonly_paths(spec,p/'release/codex',p/'auth.json')
   self.assertNotIn(str(ws/'artifacts/site-packages'),paths)
   self.assertIn(str(ws/'artifacts/deps'),paths)
 def test_remote_resource_contract_prefers_registered_cpu_threads(self):
  m=module('remote-runtime/gpu52_job.py','release_gpu_limits')
  with tempfile.TemporaryDirectory() as d:
   w=Path(d);put(w/'control/JOB.json',{'cpu_threads':12,'memory_gib':32,'cpu_slot':1})
   limits=m.resource_limits(w,{'cid':'case','threads':64,'memory_gib':200})
   self.assertEqual(limits['threads'],12);self.assertEqual(limits['memory_gib'],32)
 def test_pipeline_installs_both_tool_frontends(self):
  m=module('control/skills/kaggle-baseline-pipeline/scripts/pipeline.py','release_tool_prepare')
  with tempfile.TemporaryDirectory() as d:
   w=Path(d);m.install_research_tools(w)
   self.assertTrue((w/'artifacts/host_tool.py').is_file())
   payload='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n'
   r=subprocess.run([sys.executable,str(w/'artifacts/mcp-search/server.py')],input=payload,capture_output=True,text=True,cwd=w,check=True)
   self.assertEqual(json.loads(r.stdout)['result']['serverInfo']['name'],'search')
   cli=subprocess.run([sys.executable,str(w/'artifacts/host_tool.py'),'--help'],capture_output=True,text=True,cwd=w,check=True)
   self.assertIn('kaggle_read',cli.stdout)
 def _launch_fixture(self,root):
  c=root/'control';w=root/'workspace';c.mkdir();w.mkdir()
  spec={'task':'portable','workspace':str(w),'total_seconds':7200,'score_wait_seconds':3600,'cpu_threads':1,'cpu_slot':0,'research_seconds':3600,'delivery_seconds':3600,'max_cli_starts':4,'no_proxy_hosts':['gpu.internal']}
  put(c/'WORKSPACES.json',[spec]);put(c/'LAUNCH_HOLD.json',{'admitted_workspaces':[]});put(c/'STARTED.json',{'runs':[]});put(c/'admission/portable.json',{'status':'passed'});put(w/'control/SKILL_BINDING.json',{'baseline_mode':'fixed-p-empty-m-p0071-v1'})
  return c,w
 def test_dry_run_preserves_admission_and_forwards_only_environment_names(self):
  m=module('control/baseline-completion-20261026/admit_and_launch.py','release_dry_launch')
  with tempfile.TemporaryDirectory() as d:
   c,w=self._launch_fixture(Path(d));before=(c/'LAUNCH_HOLD.json').read_bytes();out=io.StringIO()
   with patch.object(m,'C',c),patch.object(m,'validate',return_value={'P':'p007.1','native_session_id':'native'}),patch.dict(os.environ,{'RSI_MODEL_API_KEY':'SYNTHETIC_VALUE','HTTPS_PROXY':'http://proxy.example:8080'},clear=True),patch.object(m.subprocess,'run',side_effect=AssertionError('dry run must not launch')),contextlib.redirect_stdout(out):m._launch('portable',dry_run=True)
   self.assertEqual((c/'LAUNCH_HOLD.json').read_bytes(),before)
   data=json.loads(out.getvalue());self.assertIn('RSI_KAGGLE_PROVIDER_KEY_FILE',data['requires_secure_store']);self.assertNotIn('SYNTHETIC_VALUE',out.getvalue());self.assertFalse(any(a.startswith('--setenv=RSI_MODEL_API_KEY=') for a in data['argv']))
 def test_real_launch_receives_deployment_and_proxy_settings(self):
  m=module('control/baseline-completion-20261026/admit_and_launch.py','release_service_env')
  with tempfile.TemporaryDirectory() as d:
   c,w=self._launch_fixture(Path(d))
   with patch.object(m,'C',c),patch.object(m,'validate',return_value={'P':'p007.1','native_session_id':'native'}),patch.dict(os.environ,{'RSI_KAGGLE_PROVIDER_KEY_FILE':'/private/key.env','RSI_GPU_SCAN_HOSTS':'gpu-custom','HTTPS_PROXY':'http://proxy.example:8080'},clear=True),patch.object(m.subprocess,'run',return_value=SimpleNamespace(returncode=0,stderr='')) as launch,contextlib.redirect_stdout(io.StringIO()):m._launch('portable')
   kwargs=launch.call_args.kwargs;argv=launch.call_args.args[0]
   self.assertEqual(kwargs['env']['HTTPS_PROXY'],'http://proxy.example:8080')
   self.assertEqual(kwargs['env']['RSI_GPU_SCAN_HOSTS'],'gpu-custom')
   self.assertIn('--setenv=RSI_KAGGLE_PROVIDER_KEY_FILE=/private/key.env',argv)
 def test_notebook_uses_authenticated_owner_and_exact_phase_description(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);w=root/'work';f=root/'pub';f.mkdir();(w/'nb').mkdir(parents=True);(w/'assets').mkdir()
   put(w/'nb/kernel-metadata.json',{'code_file':'main.py','enable_gpu':False});(w/'nb/main.py').write_text('print(1)')
   put(w/'assets/dataset-metadata.json',{'licenses':[{'name':'CC0-1.0'}]});put(w/'control/SCORING_ENV.json',{'status':'defined'})
   api=Mock();api.config_values={'username':'test-owner'};api.kernels_push.return_value=SimpleNamespace(version_number=1,error=None,ref='/code/test-owner/m0p002-20261027-portable');api.kernels_status.return_value=SimpleNamespace(status='complete');api.dataset_status.return_value=SimpleNamespace(status='ready')
   spec={'task':'portable','workspace':str(w),'competition':'competition','gpu_mib':0,'output_filename':'submission.csv','submission_description':'study portable mid'};clock={'delivery_deadline_epoch':time.time()+100,'score_deadline_epoch':time.time()+100}
   with patch.object(code_notebooks,'authenticate',return_value=api),patch.object(code_notebooks,'_kernel_version_state',return_value=('absent',None)):
    code_notebooks.publish_code(spec,f,{'notebook_dir':'nb','assets_dir':'assets'},clock,lambda *a,**k:None,lambda *a:(True,{}),Mock())
   self.assertEqual(json.loads((f/'platform-kernel/kernel-metadata.json').read_text())['id'].split('/')[0],'test-owner')
   self.assertEqual(json.loads((f/'platform-assets/dataset-metadata.json').read_text())['id'].split('/')[0],'test-owner')
   self.assertEqual(api.competition_submit_code.call_args.args[1],'study portable mid')
 def test_remote_transfer_and_control_use_the_same_target_user(self):
  from rsi_ml.remote_gpu import RemoteGPU
  with tempfile.TemporaryDirectory() as d:
   w=Path(d);(w/'artifacts').mkdir();(w/'artifacts/file').write_text('input')
   c=RemoteGPU({'host':'ssh-host','base':'/owned/remote','gpu':'0','gpu_limit_mib':10,'deadline_epoch':time.time()+60,'login_user':'worker'},w,w)
   import shlex
   self.assertEqual(shlex.split(c.ssh_command(['test','-f','file'])[-1])[:6],['sudo','-n','su','-','worker','-c'])
   with patch.object(c,'request',return_value={'ok':True}),patch('rsi_ml.remote_gpu.subprocess.run') as transfer:c.transfer('push',['artifacts/file'])
   self.assertIn('--rsync-path=sudo -n -u worker rsync',transfer.call_args.args[0])
 def test_model_and_public_proxy_routes_remain_separate(self):
  from rsi_ml.proxy import upstream_proxy
  with patch.dict(os.environ,{'RSI_PUBLIC_PROXY':'http://public-proxy:8080','RSI_CODEX_PROXY':'http://model-proxy:8082'}):
   self.assertEqual(upstream_proxy('chatgpt.com',True),('model-proxy',8082))
   self.assertEqual(upstream_proxy('github.com',True),('public-proxy',8080))
   self.assertIsNone(upstream_proxy('blocked.example',False))

 def test_service_raw_key_without_a_store_fails_before_admission_changes(self):
  m=module('control/baseline-completion-20261026/admit_and_launch.py','release_no_secret_argv')
  with tempfile.TemporaryDirectory() as d:
   c,w=self._launch_fixture(Path(d));before=(c/'LAUNCH_HOLD.json').read_bytes()
   with patch.object(m,'C',c),patch.object(m,'validate',return_value={'P':'p007.1','native_session_id':'native'}),patch.dict(os.environ,{'RSI_MODEL_API_KEY':'SYNTHETIC_VALUE'},clear=True),patch.object(m.subprocess,'run',side_effect=AssertionError('must not launch')):
    with self.assertRaisesRegex(ValueError,'credential-store'):m._launch('portable')
   self.assertEqual((c/'LAUNCH_HOLD.json').read_bytes(),before)

 def test_search_store_accepts_the_documented_provider_variable(self):
  from rsi_ml import baseline_search
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'provider.env';p.write_text('DEEPSEEK_API_KEY="SYNTHETIC_VALUE"\n')
   env=dict(os.environ);env.pop('DEEPSEEK_API_KEY',None)
   with patch.object(baseline_search,'SMOKE_ENV',p),patch.dict(os.environ,env,clear=True):
    self.assertEqual(baseline_search._key(),'SYNTHETIC_VALUE')
