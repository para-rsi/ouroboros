import json,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from rsi_agent import tools
class CurrentToolClientsTests(unittest.TestCase):
 def setup_workspace(self,p):
  tools.write(p/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+30})
 def test_missing_host_binding_is_an_explicit_error(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaisesRegex(ValueError,'binding'):tools.request(Path(d),'gpu_run',{'id':'one','command':['python']})
 def test_completed_request_is_polled_without_overwriting_it(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.setup_workspace(p);args={'id':'one','command':['python']};tools.write(p/'GPU_REQUEST.json',args);tools.write(p/'GPU_RESPONSE.json',{'id':'one','status':'completed'})
   before=(p/'GPU_REQUEST.json').stat().st_mtime_ns;r=tools.request(p,'gpu_run',args)
   self.assertEqual(r['status'],'completed');self.assertEqual((p/'GPU_REQUEST.json').stat().st_mtime_ns,before)
 def test_new_job_cannot_silently_replace_a_running_job(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.setup_workspace(p);tools.write(p/'GPU_REQUEST.json',{'id':'one'});tools.write(p/'GPU_RESPONSE.json',{'id':'one','status':'running'})
   with self.assertRaisesRegex(ValueError,'previous request'):tools.request(p,'gpu_run',{'id':'two','command':['python']})
 def test_one_request_id_cannot_name_different_work(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.setup_workspace(p);tools.write(p/'PUBLIC_ASSET_REQUEST.json',{'id':'one','ref':'owner/a'})
   with self.assertRaisesRegex(ValueError,'different work'):tools.request(p,'public_asset',{'id':'one','ref':'owner/b'})
 def test_mid_only_stages_an_authorized_immutable_manifest(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.setup_workspace(p)
   with self.assertRaisesRegex(ValueError,'no MID'):tools.request(p,'stage_mid',{'candidate':'one'})
   tools.write(p/'control/JOB.json',{'max_mid':1});r=tools.request(p,'stage_mid',{'candidate':'one'})
   self.assertEqual(r['status'],'staged');self.assertNotIn('submission_ref',r)
   with self.assertRaisesRegex(ValueError,'already staged'):tools.request(p,'stage_mid',{'candidate':'two'})
 def test_mid_supports_multiple_slots_when_authorized_and_reads_feedback(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.setup_workspace(p);tools.write(p/'control/JOB.json',{'max_mid':2})
   self.assertEqual(tools.request(p,'mid_status',{})['max_mid'],2)
   r1=tools.request(p,'stage_mid',{'candidate':'one'});self.assertEqual(r1['staged_count'],1)
   r2=tools.request(p,'stage_mid',{'candidate':'two'});self.assertEqual(r2['staged_count'],2)
   with self.assertRaisesRegex(ValueError,'already staged'):tools.request(p,'stage_mid',{'candidate':'three'})
   tools.write(p/'MID_FEEDBACK.json',{'items':[{'candidate':'one','phase':'scored','public_score':0.55}]})
   self.assertEqual(tools.request(p,'mid_status',{})['items'][0]['public_score'],0.55)
 def test_expired_original_clock_prevents_a_new_request(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.setup_workspace(p);tools.write(p/'control/CLOCK.json',{'research_deadline_epoch':time.time()-1})
   with self.assertRaises(TimeoutError):tools.request(p,'public_sources',{'id':'one'})
   self.assertFalse((p/'PUBLIC_SOURCE_REQUEST.json').exists())
 def test_fixed_research_cutoff_prevents_requests_during_delivery_reserve(self):
  from rsi_agent.host_tools.policy import policy
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.setup_workspace(p);tools.write(p/'.engine/research-window.json',{'research_deadline_epoch':time.time()-1})
   with self.assertRaises(TimeoutError):tools.request(p,'public_sources',{'id':'one'})
   with self.assertRaises(TimeoutError):policy(p)
   self.assertFalse((p/'PUBLIC_SOURCE_REQUEST.json').exists())
 def test_research_clients_and_service_share_the_earliest_bound_cutoff(self):
  from rsi_agent.host_tools.policy import policy
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.setup_workspace(p);original=tools.read(p/'control/BASELINE_SUPPORT.json');end=time.time()+10
   tools.write(p/'.engine/research-window.json',{'research_deadline_epoch':end})
   self.assertEqual(tools.deadline(p),end);self.assertEqual(policy(p)['deadline_epoch'],end)
   self.assertEqual(tools.read(p/'control/BASELINE_SUPPORT.json'),original)
 def test_research_response_comes_from_the_actual_bound_file_protocol(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.setup_workspace(p)
   def host(_):
    req=next((p/'artifacts/mcp-search').glob('req-*.json'));r=json.loads(req.read_text());tools.write(req.with_name('resp-'+r['id']+'.json'),{'status':'ok','text':'synthetic host response'})
   with patch.object(tools.time,'sleep',side_effect=host):r=tools.request(p,'kaggle_read',{'action':'discussion_list','competition':'synthetic'})
   self.assertEqual(r['text'],'synthetic host response')
if __name__=='__main__':unittest.main()
