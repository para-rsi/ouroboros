import io,subprocess,sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from rsi_agent import tools
from rsi_agent.host_tools import code,policy,service

class CurrentResearchServiceTests(unittest.TestCase):
 def test_registered_service_missing_is_a_startup_error(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);tools.write(p/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+30,'tool_capabilities':['kaggle_read']})
   with self.assertRaisesRegex(ValueError,'not running'):tools.serve(p)
 def test_mcp_only_exposes_the_actual_registered_capabilities(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);tools.write(p/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+30,'tool_capabilities':['kaggle_read']});tools.write(p/'artifacts/mcp-search/service.json',{'status':'running','checked_epoch':time.time()})
   self.assertEqual([t['name'] for t in tools.available(p)],['kaggle_read'])
   with self.assertRaisesRegex(ValueError,'not provided'):tools.request(p,'gpu_run',{'id':'one'})
 def test_expired_request_is_answered_without_launching_a_child(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);tools.write(p/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+30,'tool_capabilities':['kaggle_read']});req=p/'artifacts/mcp-search/req-one.json';tools.write(req,{'tool':'kaggle_read','arguments':{'action':'rules','competition':'synthetic'},'deadline_epoch':time.time()-1})
   with patch.object(service,'execute',side_effect=AssertionError('expired work must not run')):service.serve_research(p)
   self.assertEqual(tools.read(req.with_name('resp-one.json'))['error_type'],'TimeoutError')
 def test_discussion_uses_exact_requested_topic_url(self):
  with patch.object(service.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'{"status":"ok","text":"synthetic"}','')) as child:
   r=service.execute('kaggle_read',{'action':'discussion_read','competition':'synthetic','url':'https://www.kaggle.com/competitions/synthetic/discussion/12'},Path('/unused'),time.time()+20)
   self.assertEqual(r['status'],'ok');self.assertEqual(child.call_args.args[0][-1],'https://www.kaggle.com/competitions/synthetic/discussion/12')
 def test_child_process_does_not_outlive_original_tool_deadline(self):
  start=time.time()
  with self.assertRaises(subprocess.TimeoutExpired):policy.run_bounded([sys.executable,'-c','import time;time.sleep(10)'],time.time()+.2)
  self.assertLess(time.time()-start,2)
 def test_unknown_current_version_is_fetched_again_and_known_version_is_pinned(self):
  class API:
   def __init__(self):self.calls=[]
   def kernels_pull(self,ref,folder,**kw):
    self.calls.append(ref);Path(folder,'solution.py').write_text('value='+str(len(self.calls)))
  with tempfile.TemporaryDirectory() as d:
   api=API()
   pull=lambda api,ref,folder,version=None:api.kernels_pull(ref+('/'+str(version) if version is not None else ''),folder)
   with patch.object(code,'CACHE',Path(d)),patch.object(code,'host_kaggle_api',return_value=api),patch.object(code,'current_kernel_version',return_value=None),patch.object(code,'pull_kernel',side_effect=pull):
    first=code.read_code('owner/kernel',full=True);second=code.read_code('owner/kernel',full=True)
   self.assertEqual(len(api.calls),2);self.assertNotEqual(first['source'],second['source'])
   with patch.object(code,'CACHE',Path(d)),patch.object(code,'host_kaggle_api',return_value=api),patch.object(code,'current_kernel_version',return_value=3),patch.object(code,'pull_kernel',side_effect=pull):code.read_code('owner/kernel',full=True)
   self.assertEqual(api.calls[-1],'owner/kernel/3')

class ReviewRegressionTests(unittest.TestCase):
 def test_public_service_accepts_its_subset_with_external_resource_tools(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);tools.write(p/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+30,'tool_capabilities':['kaggle_read','gpu_run','stage_mid']})
   with patch.object(sys,'argv',['rsi-research-service','--workspace',str(p)]),patch.object(service,'serve_registered',create=True) as serve:service.main()
   self.assertEqual(serve.call_args.args[2],{'kaggle_read'})
 def test_hf_revision_lookup_uses_explicit_public_route(self):
  from rsi_agent.host_tools import assets
  from unittest.mock import Mock
  import os,urllib.request
  opener=Mock();response=Mock();response.__enter__=Mock(return_value=io.StringIO('{"sha":"'+'c'*40+'"}'));response.__exit__=Mock(return_value=False);opener.open.return_value=response
  with patch.dict(os.environ,{'RSI_PUBLIC_PROXY':'http://public-route','HF_TOKEN':'SYNTHETIC'}),patch.object(urllib.request,'build_opener',return_value=opener) as build:
   self.assertEqual(assets._hf_sha('owner/model'),'c'*40)
  self.assertEqual(build.call_args.args[0].proxies['https'],'http://public-route')
 def test_search_receives_the_remaining_original_window(self):
  from rsi_agent.host_tools import search
  with patch.object(search,'search',return_value=[]) as call:service.execute('web_search',{'query':'synthetic'},Path('/unused'),time.time()+.2)
  self.assertLessEqual(call.call_args.kwargs['timeout'],.2)
 def test_web_fetch_supports_offset_and_max_chars_without_losing_tail(self):
  from rsi_agent.host_tools import search
  body='A'*60000+'B'*35000
  with patch.object(search,'fetch',return_value=('Cert',body)):
   first=service.execute('web_fetch',{'url':'https://example.test/cert'},Path('/unused'),time.time()+20)
   second=service.execute('web_fetch',{'url':'https://example.test/cert','offset':first['next_offset']},Path('/unused'),time.time()+20)
   full=service.execute('web_fetch',{'url':'https://example.test/cert','max_chars':120000},Path('/unused'),time.time()+20)
  self.assertTrue(first['truncated']);self.assertEqual(first['next_offset'],60000);self.assertEqual(first['total_chars'],95000)
  self.assertFalse(second['truncated']);self.assertIsNone(second['next_offset']);self.assertEqual(first['text']+second['text'],body)
  self.assertFalse(full['truncated']);self.assertEqual(full['text'],body)

class ReviewCompletionTests(unittest.TestCase):
 def test_network_route_reaches_the_registered_service(self):
  import os
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);tools.write(p/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+20,'tool_capabilities':['kaggle_read']})
   def check(*_):self.assertEqual(os.environ['HTTPS_PROXY'],'http://public-route')
   with patch.dict(os.environ,{'RSI_PUBLIC_PROXY':'http://public-route','HTTPS_PROXY':'http://old-route'}),patch.object(sys,'argv',['service','--workspace',str(p)]),patch.object(service,'serve_registered',side_effect=check):service.main()
 def test_asset_resolution_timeout_preserves_partial_files_and_writes_failed_receipt(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);end=time.time()+20;tools.write(p/'control/BASELINE_SUPPORT.json',{'deadline_epoch':end,'tool_capabilities':['public_asset']});tools.write(p/'PUBLIC_ASSET_REQUEST.json',{'id':'one','kind':'hf','ref':'owner/model'})
   partial=p/'artifacts/public-assets/partial';partial.parent.mkdir(parents=True);partial.write_text('preserved')
   with patch.object(service,'run_bounded',side_effect=subprocess.TimeoutExpired(['worker'],20)) as run:service.serve_assets(p)
   self.assertIn('--assets-once',run.call_args.args[0]);self.assertEqual(run.call_args.args[1],end)
   self.assertEqual(tools.read(p/'PUBLIC_ASSET_RESPONSE.json')['status'],'failed');self.assertEqual(partial.read_text(),'preserved')
