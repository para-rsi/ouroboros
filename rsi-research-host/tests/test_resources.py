import json,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from rsi_ml import resources as r

class ResourcesTests(unittest.TestCase):
 def test_director_zero_own_allowance_does_not_hide_available_group_budget(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d));binding=r.read(w/'control/BASELINE_SUPPORT.json')
   ledger=Path(d)/'group-time.json';r.save(ledger,{'limit_seconds':1000,'jobs':{}})
   binding.update(gpu_seconds_budget=1000,gpu_owner_seconds_budget=0,gpu_budget_owner='director',gpu_budget_path=str(ledger));r.save(w/'control/BASELINE_SUPPORT.json',binding)
   value=r.write_context(w,registry);text=(w/'control/RESOURCE_CONTEXT.md').read_text()
   self.assertEqual(value['status']['gpu_job_wall_remaining_seconds'],0)
   self.assertEqual(value['status']['gpu_group_job_wall_remaining_seconds'],1000)
   self.assertIn('本角色自身GPU作业墙钟剩余/总额（秒）：0/0',text)
   self.assertIn('整组共享GPU作业墙钟剩余/总额（秒）：1000/1000',text)

 def test_context_exposes_registered_assets_and_distinguishes_mount_from_execution(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d));r.save(w/'control/JOB.json',{'threads':16,'memory_gib':128,'gpu_mib':81920})
   registry['execution_environments']=[{'host':'gpu52','python':'/task/scientific/bin/python','pythonpath':['/task/overlay'],'verified_scope':'imports_and_small_cuda_only'}]
   reference=r.prepare_asset(w,registry,'library/model')
   snapshot=r.write_context(w,registry,native={'threads':8,'memory_gib':64})
   self.assertEqual(snapshot['status']['task_limits']['threads'],8)
   self.assertEqual(snapshot['status']['task_limits']['memory_gib'],64)
   self.assertEqual(snapshot['assets'][0]['id'],'library/model')
   self.assertEqual(snapshot['assets'][0]['runtime_compatibility'],'not_checked')
   self.assertEqual(snapshot['prepared_references'][0]['native_view'],'prepared_for_next_native_turn_or_gpu_job')
   text=(w/'control/RESOURCE_CONTEXT.md').read_text()
   self.assertIn('library/model',text);self.assertIn('prepare',text)
   self.assertIn('/task/scientific/bin/python',text);self.assertEqual(snapshot['status']['execution_environments'],registry['execution_environments'])
   r.save(w/'control/RESOURCE_ACTIVE_MOUNTS.json',{'paths':[str(model)]})
   (model/'model-00001.safetensors').unlink()
   second=r.write_context(w,registry)
   self.assertEqual(second['prepared_references'][0]['native_view'],'mounted_at_turn_start')
   self.assertFalse(second['assets'][0]['complete_on_disk'])
   self.assertTrue(snapshot['assets'][0]['complete_on_disk'])
 def test_context_excludes_other_investigators_job_identity_and_records_scope_gaps(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d));ledger=Path(d)/'ledger.json'
   r.save(ledger,{'reservations':{'other':{'active':True,'host':'gpu3','index':1,'mib':2048,
     'cid':'other-private-investigator','job_id':'private-route-name'}}});registry['gpu_ledger']=str(ledger)
   value=r.write_context(w,registry)
   self.assertNotIn('other-private-investigator',json.dumps(value))
   self.assertNotIn('private-route-name',(w/'control/RESOURCE_CONTEXT.md').read_text())
   self.assertEqual(value['status']['active_pool_leases'][0]['mib'],2048)
   self.assertEqual(value['coverage'][0]['depth'],3)
 def test_status_call_refreshes_context_without_extending_original_binding(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d));before=r.read(w/'control/BASELINE_SUPPORT.json')
   result=r.execute(w,registry,{'action':'status'})
   self.assertEqual(r.read(w/'control/RESOURCE_CONTEXT.json')['status'],result)
   self.assertEqual(r.read(w/'control/BASELINE_SUPPORT.json'),before)
 def test_host_entry_serves_a_resource_request(self):
  from rsi_ml.host_cli import main
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d));path=Path(d)/'registry.json';r.save(path,registry)
   r.save(w/'RESOURCE_REQUEST.json',{'id':'cli-search','action':'search','query':'model'})
   self.assertEqual(main(['resources','--workspace',str(w),'--registry',str(path),'--once']),0)
   response=r.read(w/'RESOURCE_RESPONSE.json');self.assertEqual(response['status'],'ready')
   self.assertEqual(response['result']['assets'][0]['id'],'library/model')
 def test_interrupted_resource_request_resumes_the_same_receipt(self):
  from rsi_ml.baseline_requests import _begin
  with tempfile.TemporaryDirectory() as d:
   w=Path(d);request={'id':'owned','action':'prepare','asset_id':'model'};r.save(w/'RESOURCE_REQUEST.json',request)
   _,record,_,receipt=_begin(w,'RESOURCE');started=receipt['started_epoch']
   receipt['controller_pid']=None
   # A terminated host is distinguishable from the active controller.
   receipt['controller_pid']=99999999;r.save(record,receipt)
   resumed=_begin(w,'RESOURCE')[3]
   self.assertEqual(resumed['id'],'owned');self.assertEqual(resumed['started_epoch'],started)
   self.assertEqual(resumed['recovery_count'],1)
 def setup_assets(self,base):
  model=base/'library/model';model.mkdir(parents=True)
  r.save(model/'config.json',{'architectures':['ExampleVisionModel']})
  r.save(model/'model.safetensors.index.json',{'weight_map':{'weight':'model-00001.safetensors'}})
  (model/'model-00001.safetensors').write_bytes(b'weights')
  w=base/'workspace';r.save(w/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+60,'tool_capabilities':[]})
  registry={'local_host':'local','default_target':'local','hosts':{'local':{}},'roots':[{'name':'library','path':str(model.parent)}]}
  return model,w,registry
 def test_index_without_weights_cannot_be_prepared(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d));(model/'model-00001.safetensors').unlink()
   item=r.execute(w,registry,{'action':'search','query':'Vision'})['assets'][0]
   self.assertFalse(item['complete_on_disk'])
   with self.assertRaisesRegex(ValueError,'incomplete'):r.prepare_asset(w,registry,item['id'])
 def test_two_workspaces_reuse_weights_and_restore_references(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d));first=r.prepare_asset(w,registry,'library/model')
   second=Path(d)/'restored';r.save(second/'control/BASELINE_SUPPORT.json',r.read(w/'control/BASELINE_SUPPORT.json'))
   restored=r.restore_references(second,registry,r.read(w/'control/RESOURCE_REFERENCES.json'))[0]
   self.assertEqual(first['transfer']['bytes_copied'],0);self.assertEqual(restored['transfer']['bytes_copied'],0)
   self.assertEqual((second/restored['workspace_path']).resolve(),model.resolve())
   self.assertEqual(r.read(second/'control/RESOURCE_MOUNTS.json'),[str(model.resolve())])
   self.assertEqual(len(list(Path(d).rglob('*.safetensors'))),1)
 def test_prepare_reports_when_a_native_turn_needs_the_new_mount(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d))
   first=r.prepare_asset(w,registry,'library/model')
   self.assertEqual(first['native_view'],'prepared_for_next_native_turn_or_gpu_job')
   r.save(w/'control/RESOURCE_ACTIVE_MOUNTS.json',{'paths':[str(model)]})
   second=r.prepare_asset(w,registry,'library/model')
   self.assertEqual(second['native_view'],'mounted_at_turn_start')
 def test_remote_prefers_existing_shared_copy(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d));shared=Path(d)/'shared/model';shared.mkdir(parents=True)
   import shutil
   shutil.copytree(model,shared,dirs_exist_ok=True)
   registry.update(roots=[],default_target='gpu',hosts={'gpu':{'ssh':'example'}},shared_roots=[str(shared.parent)],assets=[{'id':'model','name':'model','kind':'model','locations':[{'host':'local','path':str(model)},{'host':'shared','path':str(shared)}]}])
   with patch.object(r,'target_probe',return_value={'readable':True}) as probe:result=r.prepare_asset(w,registry,'model')
   self.assertEqual(result['source_path'],str(shared));self.assertEqual(result['transfer']['bytes_copied'],0)
   self.assertEqual(probe.call_args.args[0],shared)
 def test_host_only_model_is_reported_as_stageable_not_unusable(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d));store=Path(d)/'shared';registry.update(hosts={'gpu':{'ssh':'example'}},shared_store=str(store/'assets'),shared_roots=[str(store)])
   card=r.inventory(registry)['assets'][0]
   self.assertEqual(card['execution_access']['gpu']['prepare_mode'],'stage_to_shared_store')
 def test_remote_probe_rejects_missing_weight(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d))
   with self.assertRaisesRegex(ValueError,'not readable'):r.target_probe(model,{},[{'name':'absent','bytes':1}])
 def test_budget_request_preserves_existing_limits_and_binding(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d));r.save(w/'control/JOB.json',{'gpu_mib':1024})
   path=Path(d)/'registry.json';r.save(path,registry);original=r.read(w/'control/BASELINE_SUPPORT.json')
   r.bind(w,path);first=r.read(w/'control/RESOURCE_BINDING.json');r.bind(w,path)
   result=r.execute(w,registry,{'action':'request_budget','reason':'larger candidate','resources':{'gpu_mib':81920}})
   self.assertEqual(result['status'],'requested_not_granted');self.assertEqual(result['current']['gpu_mib'],1024)
   self.assertEqual(r.read(w/'control/BASELINE_SUPPORT.json')['deadline_epoch'],original['deadline_epoch'])
   self.assertEqual(r.read(w/'control/RESOURCE_BINDING.json'),first)
   r.save(w/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()-1})
   with self.assertRaises(ValueError):r.bind(w,path)
 def test_omitted_target_stages_local_only_asset_when_pool_contains_remote_hosts(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d))
   store=Path(d)/'shared/store';registry.update(shared_store=str(store),shared_roots=[str(Path(d)/'shared')])
   pools={'gpu52':{'host':'fixture52','base':'/host52/runtime','indices':[0]}}
   with patch.dict('os.environ',{'RSI_GPU_REMOTE_POOLS':json.dumps(pools),'RSI_GPU_SCAN_HOSTS':'local,gpu52'}), \
        patch.object(r,'target_probe',return_value={'readable':True}):
    ref=r.prepare_asset(w,registry,'library/model')
   self.assertTrue(Path(ref['source_path']).is_relative_to(store.resolve()))
   self.assertEqual(r.read(w/'control/RESOURCE_MOUNTS.json'),[ref['source_path']])
   self.assertIn('gpu52',ref['execution_paths'])
 def test_resource_status_uses_login_user_for_remote_gpu_probe(self):
  with tempfile.TemporaryDirectory() as d:
   model,w,registry=self.setup_assets(Path(d))
   registry['hosts']['gpu52']={'ssh':'fixture52','login_user':'worker_user','gpu_indices':[0]}
   seen=[]
   def fake_run(cmd,**kw):
    seen.append(cmd)
    return unittest.mock.MagicMock(returncode=0,stdout='0, H100, 80000, 78000, 0\n')
   with patch.dict('os.environ',{'RSI_GPU_SCAN_HOSTS':'gpu52'}),patch.object(r.subprocess,'run',side_effect=fake_run):
    status=r.resource_status(w,registry)
   self.assertEqual(status['authorized_gpu_pool'][0]['host'],'gpu52')
   self.assertIn('sudo -n su - worker_user -c',seen[0][-1])
