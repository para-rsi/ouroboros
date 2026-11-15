"""Money admission with loopback providers only: no billable model requests."""
import copy
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from rsi_agent.director_budget import ModelBudget
from rsi_agent.task_api import TaskAPI
from unittest.mock import patch


MODEL='deepseek-flash-fixture'


class APIDollarTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.config={'started_epoch':time.time(),'condition':'D','backend':'synthetic_http_fixture',
            'budget':{'deadline_epoch':time.time()+30,'model_requests':20,'request_bytes':100000,
                      'max_output_tokens':10,'api_usd_limit':1},
            'model':{'name':MODEL,'base_url':'http://127.0.0.1:9'},
            'api_pricing':{MODEL:{'input_usd_per_million':5000,'output_usd_per_million':10000,
                'max_input_tokens':100,'max_output_tokens':10,'usage_semantics':'total_tokens',
                'source':'Synthetic arithmetic fixture, not a real price quote'}}}

    def test_request_sized_502_liabilities_preserve_research_capacity_and_recovery(self):
        config=copy.deepcopy(self.config)
        config['budget']['api_usd_limit']=30
        config['closeout']={'seconds':0,'model_requests':0,'api_usd':3}
        config['api_pricing'][MODEL].update(input_usd_per_million=.3,output_usd_per_million=1.2,
            max_input_tokens=1048576,max_output_tokens=8192,
            request_input_bound={'overhead_tokens':4096,'image_tokens':1024,'source':'Explicit text/vision fixture'})
        budget=ModelBudget(self.root,config)
        payload={'model':MODEL,'messages':[{'role':'user','content':[
            {'type':'text','text':'taxonomy '*1000},
            {'type':'image_url','image_url':{'url':'data:image/png;base64,'+'x'*100000}}]}]}
        bound=budget.request_input_bound(MODEL,payload)
        self.assertLess(bound,20000)  # Encoded image bytes are not text tokens.
        for i in range(70):
            index=budget.reserve_api('solution','teacher',MODEL,400,'task-api/'+str(i),bound)
            budget.settle_api(index,{},'chat-completions',complete=True,http_status=502)
        view=budget.api_dollars()
        self.assertEqual(view['unknown_requests'],70)
        self.assertLess(view['unknown_reserved_usd'],.5)
        self.assertFalse(budget.closeout_active())
        recovered=ModelBudget(self.root,config)
        self.assertAlmostEqual(recovered.api_dollars()['unknown_reserved_usd'],view['unknown_reserved_usd'])
        self.assertIsNotNone(recovered.reserve('executor',100,input_tokens_bound=10000))
        self.assertEqual(recovered.data['api_reservations'][0]['http_status'],502)

    def test_stateful_inputs_keep_context_bound_and_bad_bound_halts_admission(self):
        config=copy.deepcopy(self.config)
        config['api_pricing'][MODEL]['request_input_bound']={
            'overhead_tokens':1,'image_tokens':1,'source':'Fixture envelope'}
        budget=ModelBudget(self.root,config)
        bound=budget.request_input_bound(MODEL,{'input':'x'})
        self.assertLess(bound,100)
        self.assertEqual(budget.request_input_bound(MODEL,{'input':'x','previous_response_id':'old'}),100)
        self.assertEqual(budget.request_input_bound(MODEL,{'input':[{'type':'input_file','file_id':'old'}]}),100)
        index=budget.reserve_api('solution','e',MODEL,10,'task-api/1',bound)
        budget.settle_api(index,{'prompt_tokens':bound+1,'completion_tokens':1},'chat-completions')
        self.assertTrue(budget.api_dollars()['pricing_fault'])

    def test_large_solution_request_does_not_close_smaller_research_work(self):
        config=copy.deepcopy(self.config)
        config['closeout']={'seconds':0,'model_requests':0,'api_usd':.5}
        budget=ModelBudget(self.root,config)
        from rsi_agent.director_budget import APICloseoutReserved
        with self.assertRaises(APICloseoutReserved):
            budget.reserve_api('solution','e',MODEL,10,'task-api/1')
        self.assertFalse(budget.closeout_active())
        self.assertIsNotNone(budget.reserve('e',10,input_tokens_bound=10))

    def test_owner_dollar_denial_is_402_with_owner_scope_and_no_provider_request(self):
        budget=ModelBudget(self.root,self.config);budget.owner_limits['e']={'api_usd_limit':0}
        port=budget.start('fixture-key');self.addCleanup(budget.close)
        request=urllib.request.Request('http://127.0.0.1:'+str(port)+'/v1/responses',
            data=json.dumps({'model':MODEL,'input':'hi','max_output_tokens':10}).encode(),
            headers={'X-RSI-Owner':'e','Content-Type':'application/json'})
        with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        self.assertEqual(error.exception.code,402)
        denial=json.loads(error.exception.read())['error']
        self.assertEqual(denial['scope'],'owner');self.assertEqual(denial['owner_api_usd_limit'],0)
        self.assertEqual(budget.data['model_requests'],0)
        self.assertFalse(budget.closeout_active())

    def test_gateway_502_image_calls_keep_only_request_sized_liabilities(self):
        class Provider(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(502);self.end_headers();self.wfile.write(b'Bad Gateway')
        upstream=ThreadingHTTPServer(('127.0.0.1',0),Provider)
        threading.Thread(target=upstream.serve_forever,daemon=True).start()
        self.addCleanup(upstream.server_close);self.addCleanup(upstream.shutdown)
        config=copy.deepcopy(self.config);config['budget']['api_usd_limit']=30
        url='http://127.0.0.1:'+str(upstream.server_port)
        config['model']['base_url']=url
        config['solution_api']={'base_url':url}
        config['api_pricing'][MODEL].update(input_usd_per_million=.3,output_usd_per_million=1.2,
            max_input_tokens=1048576,max_output_tokens=8192,
            request_input_bound={'overhead_tokens':4096,'image_tokens':1024,'source':'Explicit fixture envelope'})
        budget=ModelBudget(self.root,config);budget.owner_limits['e']={}
        port=budget.start('fixture-secret');self.addCleanup(budget.close)
        def post(path,body):
            request=urllib.request.Request('http://127.0.0.1:'+str(port)+path,
                data=json.dumps(body).encode(),headers={'X-RSI-Owner':'e','Content-Type':'application/json'})
            try:
                with urllib.request.urlopen(request,timeout=5) as response:return response.status,json.load(response)
            except urllib.error.HTTPError as error:return error.code,error.read()
        post('/task-api/forecast',{'id':'batch','samples':70,'passes':1,'max_requests':70,'purpose':'502 recovery regression'})
        for i in range(70):
            code,value=post('/task-api/call',{'id':str(i),'forecast_id':'batch','payload':{
                'model':MODEL,'max_tokens':400,'messages':[{'role':'user','content':[
                    {'type':'text','text':'taxonomy '*1000},
                    {'type':'image_url','image_url':{'url':'data:image/png;base64,'+'x'*10000}}]}]}})
            self.assertEqual((code,value['http_status']),(200,502))
        self.assertEqual(post('/v1/responses',{'model':MODEL,'input':'still open','max_output_tokens':8192})[0],502)
        self.assertEqual(budget.data['model_requests'],1)
        self.assertEqual(budget.api_dollars()['unknown_requests'],71)
        self.assertLess(budget.api_dollars()['unknown_reserved_usd'],.5)
        self.assertFalse(budget.closeout_active())

    def test_control_and_solution_reservations_share_one_cap_and_release_only_known_cost(self):
        budget=ModelBudget(self.root,self.config)
        row=budget.reserve('researcher',10)
        self.assertAlmostEqual(budget.api_dollars()['reserved_usd'],.6)
        with self.assertRaisesRegex(ValueError,'dollar limit'):
            budget.reserve_api('solution','researcher',MODEL,10,'task-api/1')
        budget.settle_api(row['api_reservation'],{'input_tokens':10,'output_tokens':2},'responses')
        budget.reserve_api('solution','researcher',MODEL,10,'task-api/1')
        self.assertAlmostEqual(budget.api_dollars()['committed_usd'],.67)
        self.assertEqual(budget.data['model_requests'],1)
        self.assertIsNone(budget.data['cost_usd'])

    def test_concurrent_inflight_requests_cannot_overspend_the_shared_limit(self):
        budget=ModelBudget(self.root,self.config)
        def reserve(i):
            try:return budget.reserve_api('solution','e'+str(i),MODEL,10,'task-api/'+str(i))
            except ValueError:return None
        with ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(reserve,range(8)))
        self.assertEqual(sum(v is not None for v in results),1)
        self.assertAlmostEqual(budget.api_dollars()['committed_usd'],.6)

    def test_partial_usage_stays_reserved_after_recovery_and_budget_cannot_expand(self):
        budget=ModelBudget(self.root,self.config)
        index=budget.reserve_api('control','e',MODEL,10,'model/1')
        budget.settle_api(index,{'input_tokens':10,'output_tokens':2},'responses',complete=False)
        recovered=ModelBudget(self.root,self.config)
        self.assertEqual(recovered.api_dollars()['unknown_requests'],1)
        self.assertAlmostEqual(recovered.api_dollars()['reserved_usd'],.6)
        with self.assertRaisesRegex(ValueError,'dollar limit'):
            recovered.reserve_api('solution','e',MODEL,10,'task-api/1')
        changed=copy.deepcopy(self.config);changed['budget']['api_usd_limit']=2
        with self.assertRaisesRegex(ValueError,'limit changed'):ModelBudget(self.root,changed)

    def test_cache_and_reasoning_counts_follow_protocol_without_double_counting(self):
        budget=ModelBudget(self.root,self.config)
        index=budget.reserve_api('control','e',MODEL,10,'model/1')
        budget.settle_api(index,{'input_tokens':2,'cache_read_input_tokens':3,'cache_creation_input_tokens':4,
            'output_tokens':5,'output_tokens_details':{'reasoning_tokens':4}},'anthropic-messages')
        self.assertAlmostEqual(budget.api_dollars()['priced_usage_usd'],.095)
        index=budget.reserve_api('solution','e',MODEL,10,'task-api/1')
        budget.settle_api(index,{'prompt_tokens':10,'completion_tokens':5,
            'completion_tokens_details':{'reasoning_tokens':4},'prompt_tokens_details':{'cached_tokens':3}},'chat-completions')
        self.assertAlmostEqual(budget.api_dollars()['priced_usage_usd'],.195)

    def test_unknown_model_and_out_of_bound_usage_stop_further_admission(self):
        budget=ModelBudget(self.root,self.config)
        with self.assertRaisesRegex(ValueError,'not verified'):
            budget.reserve_api('solution','e','glm-flash-unpriced',10,'task-api/1')
        self.assertEqual(budget.api_dollars()['committed_usd'],0)
        index=budget.reserve_api('solution','e',MODEL,10,'task-api/1')
        budget.settle_api(index,{'prompt_tokens':100,'completion_tokens':11},'chat-completions')
        self.assertTrue(budget.api_dollars()['pricing_fault'])
        self.assertAlmostEqual(budget.api_dollars()['priced_usage_usd'],.61)
        recovered=ModelBudget(self.root,self.config)
        self.assertTrue(recovered.api_dollars()['pricing_fault'])
        with self.assertRaisesRegex(ValueError,'bounds violated'):
            recovered.reserve_api('control','e',MODEL,10,'model/1')

    def test_owner_allocation_does_not_spend_another_investigators_share(self):
        config=copy.deepcopy(self.config);config['budget']['api_usd_limit']=2
        budget=ModelBudget(self.root,config);budget.owner_limits={'i0':{'api_usd_limit':1},'i1':{'api_usd_limit':1}}
        budget.reserve_api('solution','i0',MODEL,10,'task-api/1')
        with self.assertRaisesRegex(ValueError,'Owner API dollar'):
            budget.reserve_api('solution','i0',MODEL,10,'task-api/2')
        budget.reserve_api('solution','i1',MODEL,10,'task-api/2')
        self.assertAlmostEqual(budget.api_dollars()['committed_usd'],1.2)

    def test_research_cannot_spend_the_money_reserved_for_director_closeout(self):
        config=copy.deepcopy(self.config);config['budget']['api_usd_limit']=1.2
        config['closeout']={'api_usd':.6}
        budget=ModelBudget(self.root,config)
        first=budget.reserve('researcher',10)
        budget.settle_api(first['api_reservation'],{'input_tokens':10,'output_tokens':2},'responses')
        self.assertIsNone(budget.reserve('researcher',10))
        self.assertEqual(budget.denied_reasons['researcher'],'closeout_reserved')
        self.assertTrue(budget.closeout_active())
        budget.owner_phases['director-final']='closeout'
        self.assertIsNotNone(budget.reserve('director-final',10))
        self.assertAlmostEqual(budget.api_dollars()['committed_usd'],.67)

    def test_inflight_reservations_do_not_prematurely_trigger_closeout(self):
        config=copy.deepcopy(self.config);config['budget']['api_usd_limit']=1.8
        config['closeout']={'api_usd':.6}
        budget=ModelBudget(self.root,config)
        budget.reserve_api('solution','e0',MODEL,10,'task-api/1')
        budget.reserve_api('solution','e1',MODEL,10,'task-api/2')
        self.assertAlmostEqual(budget.api_dollars()['committed_usd'],1.2)
        self.assertFalse(budget.closeout_active())

    def test_owner_deadline_blocks_a_delayed_control_request_before_spending(self):
        budget=ModelBudget(self.root,self.config)
        budget.owner_deadlines['expired']=time.time()-1
        self.assertIsNone(budget.reserve('expired',10))
        self.assertEqual(budget.denied_reasons['expired'],'owner_deadline')
        self.assertEqual(budget.data['api_reservations'],[])
        self.assertEqual(budget.data['model_requests'],0)

    def test_solution_request_queues_without_charging_when_funds_are_inflight(self):
        config=copy.deepcopy(self.config);config['solution_api']={'base_url':'http://127.0.0.1:9'}
        budget=ModelBudget(self.root,config);budget.owner_limits['e']={}
        budget.reserve_api('control','director',MODEL,10,'model/1')
        api=TaskAPI(budget,'fixture-key')
        api.handle('e','forecast',{'id':'batch','samples':1,'passes':1,'max_requests':1,'purpose':'Synthetic fixture'})
        with patch('rsi_agent.task_api.urllib.request.urlopen',side_effect=AssertionError('No provider call before admission')):
            code,result=api.handle('e','call',{'id':'queued','forecast_id':'batch',
                'payload':{'model':MODEL,'messages':[],'max_tokens':10}})
        self.assertEqual((code,result['status']),(200,'queued_not_started'))
        self.assertEqual(api.data['requests'],[])
        self.assertEqual(budget.data['model_requests'],0)
        self.assertAlmostEqual(budget.api_dollars()['reserved_usd'],.6)

    def test_batch_and_condition_caps_apply_without_counting_solution_as_control(self):
        parent_config=copy.deepcopy(self.config);parent_config['budget']['api_usd_limit']=1.5
        parent=ModelBudget(self.root/'batch',parent_config)
        parent.reserve_api('solution','previous',MODEL,10,'previous/1')
        config=copy.deepcopy(self.config);config['condition']='S'
        child=ModelBudget(self.root/'S',config,parent=parent)
        row=child.reserve('e',10)
        child.settle_api(row['api_reservation'],{'input_tokens':10,'output_tokens':2},'responses')
        child.reserve_api('solution','e',MODEL,10,'task-api/1')
        self.assertAlmostEqual(child.api_dollars()['committed_usd'],.67)
        self.assertAlmostEqual(parent.api_dollars()['committed_usd'],1.27)
        self.assertEqual(child.data['model_requests'],1);self.assertEqual(parent.data['model_requests'],1)
        self.assertEqual(parent.data['requests'][0]['api_reservation'],2)
        with self.assertRaises(ValueError):child.reserve_api('solution','e',MODEL,10,'task-api/2')

    def test_http_control_and_task_api_share_inflight_money_and_cached_calls_are_free(self):
        started=threading.Event();release=threading.Event();seen=[]
        class Provider(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));seen.append(body)
                if self.path.endswith('chat/completions'):
                    started.set();release.wait(3)
                    result={'model':MODEL,'choices':[{'message':{'content':'fixture'}}],
                            'usage':{'prompt_tokens':10,'completion_tokens':2}}
                else:
                    state='in_progress' if body.get('fixture_partial') else 'completed'
                    result={'type':'response.'+state,'response':{'status':state,'model':MODEL,
                            'usage':{'input_tokens':10,'output_tokens':2}}}
                data=json.dumps(result).encode();self.send_response(200)
                self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)))
                self.end_headers();self.wfile.write(data)
        server=ThreadingHTTPServer(('127.0.0.1',0),Provider)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        config=copy.deepcopy(self.config);config['model']['base_url']='http://127.0.0.1:'+str(server.server_port)
        config['solution_api']={'base_url':config['model']['base_url']}
        budget=ModelBudget(self.root,config);budget.owner_limits['e']={};port=budget.start('fixture-key')
        self.addCleanup(budget.close)
        def post(path,body):
            req=urllib.request.Request('http://127.0.0.1:'+str(port)+path,data=json.dumps(body).encode(),
                headers={'X-RSI-Owner':'e','Content-Type':'application/json'})
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                with opener.open(req,timeout=5) as response:return response.status,json.load(response)
            except urllib.error.HTTPError as error:return error.code,None
        self.assertEqual(post('/v1/responses',{'model':MODEL,'max_output_tokens':10})[0],200)
        post('/task-api/forecast',{'id':'batch','samples':1,'passes':1,'max_requests':1,'purpose':'Synthetic fixture'})
        call={'id':'one','forecast_id':'batch','payload':{'model':MODEL,'messages':[],'max_tokens':999}}
        with ThreadPoolExecutor(max_workers=2) as pool:
            future=pool.submit(post,'/task-api/call',call)
            self.assertTrue(started.wait(2))
            control=pool.submit(post,'/v1/responses',{'model':MODEL,'max_output_tokens':10})
            with self.assertRaises(TimeoutError):control.result(timeout=.05)
            release.set();self.assertEqual(future.result()[1]['status'],'completed')
            self.assertEqual(control.result()[0],200)
        self.assertEqual(post('/task-api/call',call)[1]['status'],'completed')
        self.assertEqual(len(seen),3);self.assertEqual(seen[1]['max_tokens'],10)
        self.assertAlmostEqual(budget.api_dollars()['priced_usage_usd'],.21)
        self.assertEqual(len(budget.data['api_reservations']),3)
        self.assertEqual(budget.data['model_requests'],2)
        post('/v1/responses',{'model':MODEL,'max_output_tokens':10,'fixture_partial':True})
        self.assertAlmostEqual(budget.api_dollars()['priced_usage_usd'],.21)
        self.assertAlmostEqual(budget.api_dollars()['reserved_usd'],.6)
        self.assertEqual(budget.api_dollars()['unknown_requests'],1)


if __name__=='__main__':unittest.main()
