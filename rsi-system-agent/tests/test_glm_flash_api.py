"""GLM deployment regression: discovery, verified prices, images and one wallet."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from rsi_agent.director_budget import ModelBudget
from rsi_agent.task_api import TaskAPI


GLM = 'glm-5.3-flash'
DS = 'deepseek-flash-fixture'


class GLMFlashAPITests(unittest.TestCase):
    def test_unpriced_glm_is_a_binding_gap_and_never_reaches_the_provider(self):
        self.exercise(bind_glm=False)

    def test_verified_glm_image_calls_share_control_dollars_and_retry_cache(self):
        self.exercise(bind_glm=True)

    def exercise(self, bind_glm):
        seen = []
        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *_): pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen.append(body)
                response = json.dumps({'model': GLM, 'choices': [{'message': {'content': '7391'}}],
                    'usage': {'prompt_tokens':64, 'completion_tokens':6,
                              'completion_tokens_details': {'reasoning_tokens':2}}}).encode()
                self.send_response(200);self.send_header('Content-Length', str(len(response)))
                self.end_headers();self.wfile.write(response)
        server = ThreadingHTTPServer(('127.0.0.1',0), Provider)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);work=root/'work';work.mkdir()
            image=work/'digits.png';image.write_bytes(b'fixture-only-image')
            # Synthetic arithmetic, not a live provider quote. Reasoning is
            # already included in completion_tokens and must not be added twice.
            base_price={'input_usd_per_million':.3,'output_usd_per_million':1.2,
                'max_input_tokens':100,'max_output_tokens':10,'usage_semantics':'total_tokens',
                'source':'Synthetic deployment fixture'}
            config={'started_epoch':time.time(),'condition':'D','backend':'synthetic_http_fixture',
                'budget':{'deadline_epoch':time.time()+20,'model_requests':10,
                    'request_bytes':10000,'max_output_tokens':10,'api_usd_limit':.000025},
                'model':{'name':DS,'base_url':'http://127.0.0.1:9'},'api_pricing':{DS:base_price},
                'solution_api':{'base_url':f'http://127.0.0.1:{server.server_port}',
                    'known_models':[DS]+([GLM] if bind_glm else []),
                    'unverified_models':[] if bind_glm else [GLM],'image_roots':[]}}
            if bind_glm:
                config['api_pricing'][GLM]={**base_price,
                    'input_usd_per_million':.075,'output_usd_per_million':.25}
            budget=ModelBudget(root,config);budget.owner_limits['e']={};budget.owner_workspaces['e']=str(work)
            api=TaskAPI(budget,'fixture-secret')
            try:
                api.handle('e','forecast',{'id':'batch','samples':3,'passes':1,
                    'max_requests':3,'purpose':'GLM binding/image/accounting regression'})
                body={'id':'first','forecast_id':'batch','payload':{'model':GLM,'max_tokens':10,
                    'messages':[{'role':'user','content':[{'type':'text','text':'Read digits'},
                        {'type':'image_url','image_url':{'url':image.as_uri()}}]}]}}
                code,result=api.handle('e','call',body)
                if not bind_glm:
                    self.assertEqual(code,400)
                    self.assertIn('pricing',result['reason'])
                    self.assertIn(GLM,api.handle('e','models',{})[1]['unverified_requested'])
                    self.assertEqual(seen,[])
                    self.assertEqual(budget.data['api_reservations'],[])
                    return
                self.assertEqual((code,result['status']),(200,'completed'))
                self.assertEqual(result['response']['model'],GLM)
                self.assertTrue(seen[0]['messages'][0]['content'][1]['image_url']['url'].startswith('data:image/png;base64,'))
                self.assertAlmostEqual(budget.api_dollars()['priced_usage_usd'],.0000063)
                self.assertEqual(api.handle('e','call',body)[1],result)
                self.assertEqual(len(seen),1)
                reservation=budget.reserve_api('control','director',DS,4,'control-fixture',10)
                budget.settle_api(reservation,{'input_tokens':10,'output_tokens':3},'responses')
                code,result=api.handle('e','call',{**body,'id':'second'})
                self.assertEqual((code,result['status']),(200,'completed'))
                code,result=api.handle('e','call',{**body,'id':'denied'})
                self.assertEqual(code,400)
                self.assertIn('Shared API dollar limit exhausted',result['reason'])
                self.assertEqual(len(seen),2)
                view=budget.api_dollars()
                self.assertAlmostEqual(view['priced_usage_usd'],.0000192)
                self.assertEqual(set(view['by_kind']),{'control','solution'})
                self.assertEqual(budget.data['model_requests'],0)
            finally:
                api.close();budget.close()
