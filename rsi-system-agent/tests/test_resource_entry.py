import json,tempfile,time,unittest,subprocess,sys
from pathlib import Path
from unittest.mock import patch
from rsi_agent import bridge,tools

class ResourceEntryTests(unittest.TestCase):
 def test_generated_descriptor_keeps_the_virtualenv_interpreter_path(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);python=root/'env/bin/python';python.parent.mkdir(parents=True);python.symlink_to(sys.executable)
   output=root/'engine.json';registry=root/'registry.json';registry.write_text('{}')
   subprocess.run([sys.executable,'-m','rsi_agent.bridge','--write-engine-config',str(output),'--resource-registry',str(registry),'--resource-service-python',str(python)],check=True,capture_output=True)
   command=json.loads(output.read_text())['command']
   self.assertEqual(command[command.index('--resource-service-python')+1],str(python))
 def fixture(self,root):
  w=Path(root)/'task';registry=Path(root)/'registry.json';tools.write(registry,{'hosts':{}})
  tools.write(w/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+30,'tool_capabilities':[]})
  return w,registry
 def test_main_entry_starts_and_stops_its_bound_service(self):
  with tempfile.TemporaryDirectory() as d:
   w,registry=self.fixture(d)
   class Process:
    stopped=False
    def __init__(self,*args,**kwargs):
     tools.write(w/'control/RESOURCE_BINDING.json',{'registry_path':str(registry),'deadline_epoch':tools.read(w/'control/BASELINE_SUPPORT.json')['deadline_epoch']})
     tools.write(w/'artifacts/resources/service.json',{'status':'running','checked_epoch':time.time()})
    def poll(self):return 0 if self.stopped else None
    def terminate(self):self.stopped=True
    def wait(self,**kwargs):return 0
   with patch.object(bridge.subprocess,'Popen',side_effect=Process) as launch:
    with bridge.resource_service(w,registry,Path('/registered/host/python')):
     self.assertEqual(tools.read(w/'artifacts/resources/service.json')['status'],'running')
    self.assertIn('rsi_ml.resources',launch.call_args.args[0])
   self.assertEqual(tools.read(w/'artifacts/resources/service.json')['status'],'stopped')
 def test_external_service_is_preserved_and_wrong_binding_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   w,registry=self.fixture(d);tools.write(w/'artifacts/resources/service.json',{'status':'running','checked_epoch':time.time()})
   binding={'registry_path':str(registry),'deadline_epoch':tools.read(w/'control/BASELINE_SUPPORT.json')['deadline_epoch']};tools.write(w/'control/RESOURCE_BINDING.json',binding)
   with patch.object(bridge.subprocess,'Popen',side_effect=AssertionError('already running')):
    with bridge.resource_service(w,registry,Path('/registered/python')):pass
   self.assertEqual(tools.read(w/'artifacts/resources/service.json')['status'],'running')
   tools.write(w/'control/RESOURCE_BINDING.json',{**binding,'registry_path':'/other/registry'})
   with self.assertRaises(ValueError):
    with bridge.resource_service(w,registry,Path('/registered/python')):pass
 def test_completed_resume_does_not_reopen_an_expired_service(self):
  with tempfile.TemporaryDirectory() as d,patch.object(bridge.subprocess,'Popen',side_effect=AssertionError('completed')):
   with bridge.resource_service(Path(d),Path('/registry'),Path('/python'),completed_resume=True):pass
