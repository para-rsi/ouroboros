"""Responses metering and real Codex/Host/MCP with localhost provider only."""
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import uuid

from rsi_agent.bridge import read_json, write_json
from rsi_agent.director_budget import ModelBudget
from rsi_agent.mcp_binding import prepare


def response(handler, item, model='fixture-responses'):
    base = {'id': 'resp_' + uuid.uuid4().hex, 'object': 'response', 'created_at': int(time.time()),
            'model': model, 'status': 'in_progress', 'output': []}
    events = [{'type': 'response.created', 'response': base},
              {'type': 'response.output_item.added', 'output_index': 0, 'item': item},
              {'type': 'response.output_item.done', 'output_index': 0, 'item': item},
              {'type': 'response.completed', 'response': {**base, 'status': 'completed', 'output': [item],
                    'usage': {'input_tokens': 3, 'output_tokens': 2, 'total_tokens': 5, 'input_tokens_details': {'cached_tokens': 1}}}}]
    handler.send_response(200)
    handler.send_header('Content-Type', 'text/event-stream')
    handler.end_headers()
    for event in events:
        handler.wfile.write(('event: ' + event['type'] + '\ndata: ' + json.dumps(event) + '\n\n').encode())
    handler.wfile.flush()


class SharedResponsesBudgetTests(unittest.TestCase):
    def test_closed_unused_batch_and_unknown_attempt_cannot_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            config={'started_epoch':time.time(),'model':{'name':'fixture','base_url':'http://127.0.0.1:9'},
                'budget':{'deadline_epoch':time.time()+30,'model_requests':10,'request_bytes':1000,'max_output_tokens':32}}
            budget=ModelBudget(folder,config)
            self.assertIsNotNone(budget.reserve('unknown-inflight',10))
            budget.close()
            resumed=ModelBudget(folder,config)
            self.assertEqual(resumed.data['model_requests'],1)
            self.assertFalse(resumed.data['requests'][0]['finished'])
            self.assertIsNone(resumed.reserve('fresh-retry',10))

    def test_stalled_response_is_interrupted_at_original_deadline(self):
        class Provider(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                self.wfile.write(b'data: {"type":"response.created"}\n\n');self.wfile.flush()
                time.sleep(2)
        server=ThreadingHTTPServer(('127.0.0.1',0),Provider)
        server.daemon_threads=True
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as folder:
            config={'started_epoch':time.time(),'model':{'name':'fixture','base_url':f'http://127.0.0.1:{server.server_port}'},
                'budget':{'deadline_epoch':time.time()+.4,'model_requests':2,'request_bytes':10000,'max_output_tokens':32}}
            budget=ModelBudget(folder,config);port=budget.start('fixture-key')
            req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/responses',data=json.dumps({'model':'fixture','stream':True}).encode(),headers={'X-RSI-Owner':'e1'})
            began=time.monotonic()
            with urllib.request.urlopen(req) as r:r.read()
            self.assertLess(time.monotonic()-began,1.5)
            budget.close()
            self.assertEqual(budget.data['requests'][0]['interrupted'],'original_deadline')

    def test_responses_cap_raw_usage_and_shared_attempt_limit_survive_reopen(self):
        records=[]
        class Provider(BaseHTTPRequestHandler):
            def log_message(self,*_): pass
            def do_POST(self):
                records.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                response(self, {'id':'msg_f','type':'message','role':'assistant','status':'completed',
                    'content':[{'type':'output_text','text':'{}','annotations':[]}]})
        server=ThreadingHTTPServer(('127.0.0.1',0),Provider)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            config={'started_epoch':time.time(),'model':{'name':'fixture-responses','base_url':f'http://127.0.0.1:{server.server_port}'},
                'budget':{'deadline_epoch':time.time()+30,'model_requests':2,'request_bytes':100000,'max_output_tokens':32}}
            parent=ModelBudget(root,config)
            children=[]
            for condition in ['S','I','D']:
                (root/condition).mkdir()
                child=ModelBudget(root/condition,{**config,'condition':condition},parent=parent)
                children.append(child);port=child.start('localhost-fixture-key')
                req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/responses',
                    data=json.dumps({'model':'fixture-responses','stream':True,'max_output_tokens':999}).encode(),headers={'X-RSI-Owner':'e1'})
                if condition=='D':
                    with self.assertRaises(urllib.error.HTTPError) as raised:urllib.request.urlopen(req)
                    self.assertEqual(raised.exception.code,429)
                else:
                    with urllib.request.urlopen(req) as r:r.read()
            for child in children:child.close()
            parent.close()
            self.assertEqual(len(records),2)
            self.assertTrue(all(path=='/v1/responses' and body['max_output_tokens']==32 for path,body in records))
            self.assertEqual(parent.data['model_requests'],2)
            self.assertEqual(parent.data['input_tokens'],6)
            self.assertEqual(parent.data['output_tokens'],4)
            self.assertEqual({r['owner'] for r in parent.data['requests']},{'S/e1','I/e1'})
            self.assertEqual(parent.data['requests'][0]['usage']['input_tokens_details']['cached_tokens'],1)
            reopened=ModelBudget(root,config)
            self.assertIsNone(reopened.reserve('D/another',1))


@unittest.skipUnless(os.environ.get('RSI_TEST_HOST_SOURCE') and os.environ.get('RSI_TEST_CODEX'), 'Explicit installed Host/Codex paths required')
class CodexNativeTests(unittest.TestCase):
    def test_installed_codex_real_mcp_and_json_return_in_host_namespace(self):
        host=os.environ['RSI_TEST_HOST_SOURCE'];codex=os.environ['RSI_TEST_CODEX']
        output=os.environ.get('RSI_CODEX_TEST_OUTPUT')
        if output:Path(output).mkdir(parents=True,exist_ok=False)
        with nullcontext(output) if output else tempfile.TemporaryDirectory() as folder:
            root=Path(folder);work=root/'workspace';work.mkdir()
            model=root/'existing-model';model.mkdir();(model/'config.json').write_text('{}')
            (model/'model.safetensors').write_bytes(b'fixture-only')
            registry=root/'registry.json';write_json(registry,{'roots':[],'assets':[
                {'id':'fixture-existing-model','kind':'model','locations':[{'host':'local','path':str(model)}]}],
                'hosts':{'local':{}},'shared_roots':[]})
            deadline=time.time()+60
            capabilities=['web_search','web_fetch','kaggle_read','public_sources','public_asset','resources']
            binding=prepare(work,{'mcp':{'required':True,'tool_capabilities':capabilities,
                'binding':{'competition':'titanic','direction':'higher'},'research_service_python':sys.executable,
                'resource_registry':str(registry),'resource_service_python':sys.executable}},deadline,host)
            records=[]
            result={'schema_version':1,'task_id':'fixture','status':'completed','conclusion':'Local transport fixture',
                'reason':'No real model used','evidence_level':'localhost_fixture','evaluation':{'config':{},'results':{}},
                'negative_findings':[],'artifacts':[],'raw_records':[],'candidate':None,'next_plan':None}
            def names(tools,prefix=''):
                found=[]
                for item in tools:
                    if item.get('type')=='namespace':found+=names(item.get('tools',[]),item['name']+'.')
                    elif item.get('name'):found.append(prefix+item['name'])
                return found
            class Provider(BaseHTTPRequestHandler):
                def log_message(self,*_):pass
                def do_POST(self):
                    body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));records.append(body)
                    tools=names(body.get('tools',[]))
                    if len(records)==1:
                        resource=next((x for x in tools if x.startswith('mcp__research.') and x.endswith('resources')),None)
                        if resource is None:
                            self.send_error(400,'Required MCP tool missing');return
                        namespace,name=resource.rsplit('.',1)
                        item={'id':'fc_fixture','type':'function_call','call_id':'call_fixture','name':name,'namespace':namespace,
                              'arguments':json.dumps({'action':'list'}),'status':'completed'}
                    elif len(records)==5:
                        base={'id':'resp_length','object':'response','created_at':int(time.time()),
                              'model':'fixture-responses','status':'in_progress','output':[]}
                        events=[{'type':'response.created','response':base},
                            {'type':'response.incomplete','response':{**base,'status':'incomplete',
                                'incomplete_details':{'reason':'max_output_tokens'},
                                'usage':{'input_tokens':3,'output_tokens':256,'total_tokens':259}}}]
                        self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                        for event in events:self.wfile.write(('event: '+event['type']+'\ndata: '+json.dumps(event)+'\n\n').encode())
                        self.wfile.flush();return
                    else:
                        item={'id':'msg_final','type':'message','role':'assistant','status':'completed',
                              'content':[{'type':'output_text','text':'```json\n'+json.dumps(result)+'\n```','annotations':[]}]}
                    response(self,item)
            server=ThreadingHTTPServer(('127.0.0.1',0),Provider)
            threading.Thread(target=server.serve_forever,daemon=True).start()
            self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
            budget=ModelBudget(root,{'started_epoch':time.time(),'model':{'name':'fixture-responses','base_url':f'http://127.0.0.1:{server.server_port}'},
                'budget':{'deadline_epoch':deadline,'model_requests':7,'request_bytes':32*1024**2,'max_output_tokens':256,'api_usd_limit':10},
                'api_pricing':{'fixture-responses':{'source':'Localhost synthetic price; no real charges',
                    'usage_semantics':'total_tokens','input_usd_per_million':1,'output_usd_per_million':3,
                    'max_input_tokens':1048576,'max_output_tokens':256}}})
            port=budget.start('localhost-fixture-key')
            spec={'backend':'native','owner':'codex-fixture','role':'executor','workspace':str(work),'evidence':str(root/'native'),
                'output':str(work/'RETURN.json'),'session':str(uuid.uuid4()),'model':'fixture-responses',
                'native':{'executor':'codex','host_source':host,'codex':codex,'python':sys.executable},
                'prompt':'Long feedback START\n'+'record '*40000+'\nLong feedback END',
                'gateway_port':port,'max_output_tokens':256,'deadline_epoch':deadline,'readonly':[],**binding}
            path=root/'SPEC.json';write_json(path,spec)
            done=subprocess.run([sys.executable,'-m','rsi_agent.director_native',str(path)],capture_output=True,timeout=75)
            self.addCleanup(budget.close);write_json(root/'PROVIDER_REQUESTS.json',records)
            self.assertEqual(done.returncode,0,(done.stderr,(root/'native/stderr.log').read_text() if (root/'native/stderr.log').exists() else (root/'native/EXIT.json').read_text()))
            self.assertEqual(read_json(work/'RETURN.json'),result)
            self.assertEqual(read_json(work/'RESOURCE_RESPONSE.json')['status'],'ready')
            self.assertIn('fixture-existing-model',(root/'native/PROMPT.txt').read_text())
            self.assertEqual(read_json(root/'native/RESOURCE_CONTEXT.json')['assets'][0]['id'],'fixture-existing-model')
            self.assertEqual(len(records),2)
            self.assertIn('Long feedback END',json.dumps(records[0]['input']))
            self.assertIn('fixture-existing-model',json.dumps(records[0]['input']))
            self.assertTrue(any(item.get('type')=='function_call_output' for item in records[-1].get('input',[])))
            self.assertFalse(any(x.endswith('spawn_agent') for x in names(records[0]['tools'])))
            self.assertTrue(set(capabilities)<={x.rsplit('.',1)[-1] for x in names(records[0]['tools']) if x.startswith('mcp__research.')})
            self.assertEqual(read_json(root/'native/EXIT.json')['executor'],'codex')
            self.assertEqual(read_json(work/'artifacts/resources/service.json')['status'],'stopped')
            self.assertEqual(read_json(work/'artifacts/mcp-search/service.json')['status'],'stopped')
            actual=read_json(root/'native/EXIT.json')['session_id']
            first_final=Path(read_json(root/'native/CODEX_CLI.json')['final_message'])
            original=first_final.read_bytes()
            for number in [1,2]:
                spec.update(resume=True,session=actual,evidence=str(root/f'native-resume-{number}'),
                            output=str(work/f'RETURN-resume-{number}.json'))
                write_json(path,spec)
                done=subprocess.run([sys.executable,'-m','rsi_agent.director_native',str(path)],capture_output=True,timeout=75)
                self.assertEqual(done.returncode,0,done.stderr)
                self.assertEqual(read_json(root/f'native-resume-{number}/EXIT.json')['session_id'],actual)
                self.assertGreaterEqual(read_json(root/f'native-resume-{number}/RESOURCE_CONTEXT.json')['checked_epoch'],
                    read_json(root/'native/RESOURCE_CONTEXT.json')['checked_epoch'])
                final=Path(read_json(root/f'native-resume-{number}/CODEX_CLI.json')['final_message'])
                self.assertNotEqual(final,first_final)
                self.assertEqual(read_json(work/f'RETURN-resume-{number}.json'),result)
            self.assertEqual(first_final.read_bytes(),original)
            spec.update(resume=True,session=actual,evidence=str(root/'native-length'),output=str(work/'RETURN-length.json'))
            write_json(path,spec)
            truncated=subprocess.run([sys.executable,'-m','rsi_agent.director_native',str(path)],capture_output=True,timeout=75)
            self.assertNotEqual(truncated.returncode,0)
            from rsi_agent.director import native_recovery_reason
            self.assertEqual(native_recovery_reason(root/'native-length'),'output_length')
            spec.update(evidence=str(root/'native-after-length'),output=str(work/'RETURN-after-length.json'),
                prompt='Previous response was truncated. Inspect existing artifacts and continue in smaller pieces; original cap and deadline remain.')
            write_json(path,spec)
            resumed=subprocess.run([sys.executable,'-m','rsi_agent.director_native',str(path)],capture_output=True,timeout=75)
            self.assertEqual(resumed.returncode,0,resumed.stderr)
            self.assertEqual(read_json(root/'native-after-length/EXIT.json')['session_id'],actual)
            self.assertEqual(read_json(work/'RETURN-after-length.json'),result)
            self.assertTrue(all(x['max_output_tokens']==256 for x in records))
            write_json(root/'PROVIDER_REQUESTS.json',records)
            budget.close()
            self.assertGreater(budget.api_dollars()['priced_usage_usd'],0)
            self.assertEqual(budget.api_dollars()['reserved_usd'],0)

if __name__=='__main__':unittest.main()
