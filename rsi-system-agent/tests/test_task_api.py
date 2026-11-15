"""Task inference uses the existing gateway without borrowing control-call budget."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from rsi_agent.director_budget import ModelBudget
from rsi_agent.task_api import TaskAPI
from rsi_agent.bridge import write_json


class TaskAPITests(unittest.TestCase):
    def test_live_solution_summary_does_not_race_with_a_provider_completion(self):
        release = threading.Event()
        provider_waiting = threading.Event()
        socket_registered = threading.Event()
        response_saved = threading.Event()
        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *_): pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200);self.end_headers();self.wfile.flush()
                provider_waiting.set()
                if not release.wait(5): return
                body = json.dumps({'model':'fixture', 'usage':{
                    'prompt_tokens':7,'completion_tokens':3},'choices':[]}).encode()
                self.wfile.write(body)
        server = ThreadingHTTPServer(('127.0.0.1',0), Provider)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            config={'started_epoch':time.time(),'budget':{'deadline_epoch':time.time()+15,
                'model_requests':10,'request_bytes':10000,'max_output_tokens':32},
                'model':{},'solution_api':{'base_url':f'http://127.0.0.1:{server.server_port}',
                    'known_models':['deepseek-flash-fixture'],'image_roots':[]}}
            budget=ModelBudget(tmp,config);budget.owner_limits['e']={}
            api=TaskAPI(budget,'fixture-only')
            api.handle('e','forecast',{'id':'batch','samples':1,'passes':1,
                'max_requests':1,'purpose':'Concurrent ledger regression'})
            original=write_json;main_thread=threading.current_thread()
            def write(path,value):
                if Path(path)==api.path and threading.current_thread()==main_thread:
                    parts=[]
                    for part in json.JSONEncoder().iterencode(value):
                        parts.append(part)
                        if part=='"model_requested"':
                            release.set();self.assertTrue(response_saved.wait(5))
                    return original(path,json.loads(''.join(parts)))
                return original(path,value)
            result=[]
            worker=threading.Thread(target=lambda:result.append(api.handle('e','call',{
                'id':'once','forecast_id':'batch','payload':{'model':'deepseek-flash-fixture',
                'messages':[{'role':'user','content':'fixture'}],'max_tokens':16}})))
            try:
                with patch('rsi_agent.task_api.write_json',side_effect=write), \
                     patch('rsi_agent.task_api.threading.Timer') as timer:
                    timer.return_value.cancel.side_effect=response_saved.set
                    timer.return_value.start.side_effect=socket_registered.set
                    worker.start();self.assertTrue(provider_waiting.wait(5))
                    self.assertTrue(socket_registered.wait(5))
                    with api.lock:api.save()
                    worker.join(5)
                self.assertFalse(worker.is_alive())
                self.assertEqual(result[0][1]['status'],'completed')
                ledger=json.loads(api.path.read_text())
                self.assertEqual((ledger['prompt_tokens'],ledger['completion_tokens']),(7,3))
            finally:
                release.set();worker.join(5);api.close();budget.close()

    def test_resume_recovers_all_records_beyond_the_short_live_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);deadline=time.time()+30
            config={'started_epoch':time.time(),'condition':'S','backend':'simulation',
                'budget':{'deadline_epoch':deadline,'model_requests':10,'request_bytes':100000,'max_output_tokens':8192},
                'model':{'name':'fixture','base_url':'http://127.0.0.1:9'},
                'solution_api':{'base_url':'http://127.0.0.1:9'}}
            budget=ModelBudget(root,config);budget.owner_limits['e1']={}
            forecast={'id':'batch','samples':25,'passes':1,'max_requests':25,'purpose':'Historical metadata fixture'}
            write_json(root/'EXPERIMENT_API_COST.json',{'forecasts':{'e1/batch':{'owner':'e1','estimate':forecast}},'requests':[]})
            for i in range(25):
                folder=root/'task-api'/str(i+1);body={'id':str(i),'forecast_id':'batch','payload':{'model':'deepseek-flash-fixture','messages':[]}}
                write_json(folder/'request.json',body);write_json(folder/'response.json',{'status':'completed','id':str(i)})
                write_json(folder/'meta.json',{'index':i+1,'owner':'e1','id':str(i),'forecast':'e1/batch',
                    'request':str(folder/'request.json'),'result':str(folder/'response.json'),'finished':True,
                    'usage':{'prompt_tokens':10,'completion_tokens':5}})
            api=TaskAPI(budget,'fixture-secret');api.save()
            summary=json.loads((root/'EXPERIMENT_API_COST.json').read_text())
            self.assertEqual((summary['request_count'],len(summary['requests']),summary['prompt_tokens']),(25,20,250))
            recovered=TaskAPI(budget,'fixture-secret')
            first=json.loads((root/'task-api/1/request.json').read_text())
            self.assertEqual(recovered.handle('e1','call',first)[1],{'status':'completed','id':'0'})
            self.assertEqual(recovered.handle('e1','call',{**first,'id':'new'})[0],400)
            self.assertEqual(budget.data['model_requests'],0);budget.close()

    def test_forecast_scope_image_resolution_separate_meter_and_retry_cache(self):
        requests=[]
        class Provider(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                self.server.assert_key(self.headers.get('Authorization'))
                requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                value=json.dumps({'model':'deepseek-flash-fixture','choices':[{'message':{'content':'fixture'}}],
                    'usage':{'prompt_tokens':10,'completion_tokens':5,'completion_tokens_details':{'reasoning_tokens':3}}}).encode()
                self.send_response(200);self.send_header('Content-Length',str(len(value)));self.end_headers();self.wfile.write(value)
        upstream=ThreadingHTTPServer(('127.0.0.1',0),Provider)
        upstream.assert_key=lambda key:self.assertEqual(key,'Bearer fixture-secret')
        threading.Thread(target=upstream.serve_forever,daemon=True).start()
        self.addCleanup(upstream.server_close);self.addCleanup(upstream.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);work=root/'work';work.mkdir();image=work/'image.webp';image.write_bytes(b'fixture-image')
            deadline=time.time()+30
            config={'started_epoch':time.time(),'condition':'D','backend':'simulation',
                'budget':{'deadline_epoch':deadline,'model_requests':10,'request_bytes':100000,'max_output_tokens':8192},
                'model':{'name':'deepseek-flash-fixture','base_url':'http://127.0.0.1:9'},
                'solution_api':{'base_url':'http://127.0.0.1:'+str(upstream.server_port),'image_roots':[],
                                'known_models':['deepseek-flash-fixture']}}
            budget=ModelBudget(root,config);budget.owner_limits['e1']={};budget.owner_workspaces['e1']=str(work)
            port=budget.start('fixture-secret')
            def post(action,body,owner='e1'):
                request=urllib.request.Request('http://127.0.0.1:'+str(port)+'/task-api/'+action,
                    data=json.dumps(body).encode(),headers={'X-RSI-Owner':owner,'Content-Type':'application/json'})
                opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                try:
                    with opener.open(request,timeout=5) as response:return response.status,json.load(response)
                except urllib.error.HTTPError as error:return error.code,json.load(error)
            try:
                call={'id':'first','forecast_id':'batch','payload':{'model':'deepseek-flash-fixture',
                    'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':image.as_uri()}}]}],'max_tokens':32}}
                self.assertEqual(post('call',call)[0],400)
                forecast={'id':'batch','samples':1,'passes':1,'max_requests':1,'purpose':'Synthetic interface fixture'}
                self.assertEqual(post('forecast',forecast)[1]['status'],'reported')
                code,value=post('call',call);self.assertEqual(code,200);self.assertEqual(value['status'],'completed')
                self.assertTrue(requests[0]['messages'][0]['content'][0]['image_url']['url'].startswith('data:image/webp;base64,'))
                self.assertEqual(post('call',call)[1],value);self.assertEqual(len(requests),1)
                self.assertEqual(post('call',{**call,'id':'too-many'})[0],400)
                self.assertEqual(post('call',{**call,'id':'high-tier','payload':{'model':'expensive-pro'}})[0],400)
                ledger=json.loads((root/'EXPERIMENT_API_COST.json').read_text())
                self.assertEqual((ledger['request_count'],ledger['prompt_tokens'],ledger['completion_tokens']),(1,10,5))
                self.assertEqual(budget.data['model_requests'],0)
                self.assertEqual(post('cost',{},'other')[1]['requests'],[])
                self.assertNotIn('fixture-secret',(root/'EXPERIMENT_API_COST.json').read_text())
                self.assertEqual(len(list((root/'task-api').glob('*/request.json'))),1)
            finally:budget.close()


if __name__=='__main__':unittest.main()
