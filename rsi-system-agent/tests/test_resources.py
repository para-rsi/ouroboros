import tempfile,time,unittest,threading
from pathlib import Path
from rsi_agent import tools

class ResourceClientTests(unittest.TestCase):
 def test_in_progress_receipt_does_not_end_a_resource_call(self):
  # The file bridge publishes running before it finishes inventory/probing.
  with tempfile.TemporaryDirectory() as d:
   w=Path(d);tools.write(w/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+10,'tool_capabilities':['resources']})
   tools.write(w/'artifacts/resources/service.json',{'status':'running','checked_epoch':time.time()})
   def worker():
    for number in range(2):
     path=w/'RESOURCE_REQUEST.json'
     while not path.exists() or tools.read(path).get('id')!=str(number):time.sleep(.01)
     rid=tools.read(path)['id'];tools.write(w/'RESOURCE_RESPONSE.json',{'id':rid,'status':'running'})
     time.sleep(.1);tools.write(w/'RESOURCE_RESPONSE.json',{'id':rid,'status':'ready','result':{'done':True}})
   thread=threading.Thread(target=worker,daemon=True);thread.start()
   for number in range(2):self.assertEqual(tools.request(w,'resources',{'id':str(number),'action':'list'})['status'],'ready')
   thread.join(timeout=1);self.assertFalse(thread.is_alive())
 def test_legacy_binding_does_not_advertise_unprovided_resources(self):
  with tempfile.TemporaryDirectory() as d:
   self.assertNotIn('resources',[x['name'] for x in tools.available(Path(d))])
 def test_resource_service_has_independent_liveness(self):
  with tempfile.TemporaryDirectory() as d:
   w=Path(d);tools.write(w/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+60,'tool_capabilities':['resources']})
   with self.assertRaisesRegex(ValueError,'resource service'):tools.available(w)
   tools.write(w/'artifacts/resources/service.json',{'status':'running','checked_epoch':time.time()})
   self.assertEqual([x['name'] for x in tools.available(w)],['resources'])
   tools.write(w/'artifacts/resources/service.json',{'status':'running','checked_epoch':time.time()-30})
   with self.assertRaisesRegex(ValueError,'resource service'):tools.available(w)
