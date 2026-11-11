import json,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from rsi_ml import resources as r

class ResourcesTests(unittest.TestCase):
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
