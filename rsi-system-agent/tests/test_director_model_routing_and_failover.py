"""Unit tests for director_model routing, OpenAI-strict output schemas, and upstream failover."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from rsi_agent.director import validate
from rsi_agent.director_budget import ModelBudget, _should_bypass_proxy
from rsi_agent.director_native import output_schema


def _assert_openai_strict_schema(testcase, node, path='root'):
    testcase.assertIsInstance(node, dict, f'{path} must be a schema object')
    testcase.assertTrue(node, f'{path} must not be an empty {{}} schema')
    if 'anyOf' in node:
        testcase.assertIsInstance(node['anyOf'], list, f'{path}.anyOf must be a list')
        testcase.assertTrue(node['anyOf'], f'{path}.anyOf must be non-empty')
        for idx, branch in enumerate(node['anyOf']):
            _assert_openai_strict_schema(testcase, branch, f'{path}.anyOf[{idx}]')
        return
    testcase.assertIn('type', node, f'{path} must declare an explicit type')
    node_type = node['type']
    if node_type == 'object' or (isinstance(node_type, list) and 'object' in node_type):
        testcase.assertIs(node.get('additionalProperties'), False,
                          f'{path} must set additionalProperties=False')
        props = node.get('properties')
        testcase.assertIsInstance(props, dict, f'{path} must declare properties')
        required = node.get('required')
        testcase.assertIsInstance(required, list, f'{path} must declare required')
        testcase.assertEqual(set(required), set(props.keys()),
                             f'{path} required keys must match properties exactly')
        for key, child in props.items():
            _assert_openai_strict_schema(testcase, child, f'{path}.{key}')
    elif node_type == 'array':
        testcase.assertIn('items', node, f'{path} array must declare items')
        _assert_openai_strict_schema(testcase, node['items'], f'{path}[]')


def _base_config(primary_url, fallback_url=None, director_model=None):
    model = {'name': 'exec-model', 'base_url': primary_url}
    if fallback_url:
        model['fallback_base_url'] = fallback_url
    cfg = {
        'schema_version': 1,
        'condition': 'D',
        'backend': 'simulation',
        'max_executors': 2,
        'started_epoch': time.time(),
        'model': model,
        'budget': {
            'deadline_epoch': int(time.time()) + 300,
            'max_output_tokens': 512,
            'gpu_seconds': 0,
        },
        'task': {'startpoint': '/tmp'},
        'inputs': {'p_path': '/tmp', 'm_path': '/tmp', 'p_version': 'test', 'm_version': 'test'},
    }
    if director_model:
        cfg['director_model'] = director_model
    return cfg


def _post_gateway(port, owner, payload, path='/v1/responses'):
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        f'http://127.0.0.1:{port}{path}',
        data=body,
        headers={'Content-Type': 'application/json', 'X-RSI-Owner': owner},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode('utf-8')
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode('utf-8', 'replace')


class DirectorModelRoutingAndFailoverTests(unittest.TestCase):
    def test_output_schema_is_openai_strict_for_director_and_executor(self):
        d_schema = output_schema('director')
        e_schema = output_schema('executor')
        _assert_openai_strict_schema(self, d_schema, 'director')
        _assert_openai_strict_schema(self, e_schema, 'executor')
        # Ensure existing optional contract fields remain represented cleanly.
        self.assertIn('mid_submit', d_schema['properties'])
        self.assertIn('api_usd_limit', d_schema['properties']['tasks']['items']['properties']['budget']['properties'])
        self.assertIn('shared_artifacts', e_schema['properties'])

    def test_validate_checks_director_model_pricing(self):
        cfg = _base_config(
            'http://127.0.0.1:1',
            director_model={'name': 'dir-model'},
        )
        cfg['backend'] = 'native'
        cfg['budget']['api_usd_limit'] = 10.0
        cfg['api_pricing'] = {
            'exec-model': {'input_per_million_usd': 1.0, 'output_per_million_usd': 2.0, 'max_output_tokens': 1024},
            # dir-model intentionally missing
        }
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_director_model_prefix_gate_routes_director_and_executors(self):
        seen = []

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen.append(data['model'])
                body = json.dumps({'type': 'response.completed', 'response': {'model': data['model'], 'usage': {'input_tokens': 10, 'output_tokens': 5}}}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = _base_config(f'http://127.0.0.1:{srv.server_address[1]}', director_model={'name': 'dir-model'})
                budget = ModelBudget(Path(tmp), cfg)
                port = budget.start('primary-key')
                try:
                    # director-0 with dir-model -> 200
                    st, _ = _post_gateway(port, 'director-0', {'model': 'dir-model', 'max_output_tokens': 64})
                    self.assertEqual(st, 200)
                    # director-12 with wrong (executor) model -> 400
                    st, _ = _post_gateway(port, 'director-12', {'model': 'exec-model', 'max_output_tokens': 64})
                    self.assertEqual(st, 400)
                    # executor task with exec-model -> 200
                    st, _ = _post_gateway(port, 'task-alpha', {'model': 'exec-model', 'max_output_tokens': 64})
                    self.assertEqual(st, 200)
                    # executor task trying to use director model -> 400
                    st, _ = _post_gateway(port, 'task-alpha', {'model': 'dir-model', 'max_output_tokens': 64})
                    self.assertEqual(st, 400)
                    self.assertEqual(seen, ['dir-model', 'exec-model'])
                finally:
                    budget.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_primary_402_failover_and_cooldown_latch(self):
        hits = {'primary': 0, 'fallback': 0}
        auths = {'primary': [], 'fallback': []}

        class Primary402(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                hits['primary'] += 1
                auths['primary'].append(self.headers.get('Authorization'))
                _ = self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(402)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"error":"insufficient quota balance"}')

        class Fallback200(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                hits['fallback'] += 1
                auths['fallback'].append(self.headers.get('Authorization'))
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                body = json.dumps({'type': 'response.completed', 'response': {'model': data['model'], 'usage': {'input_tokens': 12, 'output_tokens': 6}}}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(body)

        p_srv = ThreadingHTTPServer(('127.0.0.1', 0), Primary402)
        f_srv = ThreadingHTTPServer(('127.0.0.1', 0), Fallback200)
        threading.Thread(target=p_srv.serve_forever, daemon=True).start()
        threading.Thread(target=f_srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = _base_config(
                    f'http://127.0.0.1:{p_srv.server_address[1]}',
                    fallback_url=f'http://127.0.0.1:{f_srv.server_address[1]}',
                )
                with patch.dict(os.environ, {'KAGGLE_AUTO_FALLBACK_API_KEY': 'fb-secret-token'}):
                    budget = ModelBudget(Path(tmp), cfg)
                    port = budget.start('pri-secret-token')
                    try:
                        # First call hits primary (402) and fails over transparently to fallback (200).
                        st1, _ = _post_gateway(port, 't1', {'model': 'exec-model', 'max_output_tokens': 64})
                        self.assertEqual(st1, 200)
                        # Second call goes directly to fallback due to cooldown latch (primary hit count remains 1).
                        st2, _ = _post_gateway(port, 't1', {'model': 'exec-model', 'max_output_tokens': 64})
                        self.assertEqual(st2, 200)
                        self.assertEqual(hits['primary'], 1)
                        self.assertEqual(hits['fallback'], 2)
                        self.assertEqual(auths['primary'], ['Bearer pri-secret-token'])
                        self.assertEqual(auths['fallback'], ['Bearer fb-secret-token', 'Bearer fb-secret-token'])
                        reqs = budget.data['requests']
                        self.assertEqual(reqs[0]['upstream'], 'fallback')
                        self.assertEqual(reqs[0]['primary_failover_status'], 402)
                        self.assertEqual(reqs[1]['upstream'], 'fallback')
                        self.assertNotIn('primary_failover_status', reqs[1])
                    finally:
                        budget.close()
        finally:
            p_srv.shutdown()
            p_srv.server_close()
            f_srv.shutdown()
            f_srv.server_close()

    def test_without_fallback_402_passes_through_unchanged(self):
        class Primary402(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                _ = self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(402)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"error":"quota exceeded"}')

        p_srv = ThreadingHTTPServer(('127.0.0.1', 0), Primary402)
        threading.Thread(target=p_srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = _base_config(f'http://127.0.0.1:{p_srv.server_address[1]}')
                budget = ModelBudget(Path(tmp), cfg)
                port = budget.start('pri-key')
                try:
                    st, _ = _post_gateway(port, 't1', {'model': 'exec-model', 'max_output_tokens': 64})
                    self.assertEqual(st, 402)
                    self.assertEqual(budget.data['requests'][0]['upstream'], 'primary')
                finally:
                    budget.close()
        finally:
            p_srv.shutdown()
            p_srv.server_close()

    def test_should_bypass_proxy_for_localhost_and_phanthy(self):
        self.assertTrue(_should_bypass_proxy('http://127.0.0.1:8789/v1/responses'))
        self.assertTrue(_should_bypass_proxy('http://localhost:8789/v1/messages'))
        self.assertTrue(_should_bypass_proxy('http://172.28.4.3:4000/v1/responses'))
        self.assertTrue(_should_bypass_proxy('https://cloud.phanthy.com/phanrouter/v1/responses'))
        self.assertTrue(_should_bypass_proxy('https://code.phanthy.com/v1/responses'))
        self.assertFalse(_should_bypass_proxy('https://api.openai.com/v1/responses'))
        with patch.dict(os.environ, {'RSI_MODEL_DIRECT_HOSTS': 'oneapi.internal,custom.lan'}):
            self.assertTrue(_should_bypass_proxy('https://sub.custom.lan/v1/responses'))
            self.assertFalse(_should_bypass_proxy('https://api.kaggle.com/v1'))

    def test_fallback_upstream_model_rewrites_model_on_failover_and_cooldown(self):
        seen_models = {'primary': [], 'fallback': []}

        class Primary402(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen_models['primary'].append(data['model'])
                self.send_response(402)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"error":"insufficient quota balance"}')

        class Fallback200(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen_models['fallback'].append(data['model'])
                body = json.dumps({'type': 'response.completed', 'response': {'model': data['model'], 'usage': {'input_tokens': 12, 'output_tokens': 6}}}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(body)

        p_srv = ThreadingHTTPServer(('127.0.0.1', 0), Primary402)
        f_srv = ThreadingHTTPServer(('127.0.0.1', 0), Fallback200)
        threading.Thread(target=p_srv.serve_forever, daemon=True).start()
        threading.Thread(target=f_srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = _base_config(
                    f'http://127.0.0.1:{p_srv.server_address[1]}',
                    fallback_url=f'http://127.0.0.1:{f_srv.server_address[1]}',
                )
                cfg['model']['fallback_upstream_model'] = 'phanrouter-deepseek-v4.1-flash-1017'
                with patch.dict(os.environ, {'KAGGLE_AUTO_FALLBACK_API_KEY': 'fb-secret-token'}):
                    budget = ModelBudget(Path(tmp), cfg)
                    port = budget.start('pri-secret-token')
                    try:
                        st1, _ = _post_gateway(port, 't1', {'model': 'exec-model', 'max_output_tokens': 64})
                        st2, _ = _post_gateway(port, 't1', {'model': 'exec-model', 'max_output_tokens': 64})
                        self.assertEqual(st1, 200)
                        self.assertEqual(st2, 200)
                        self.assertEqual(seen_models['primary'], ['exec-model'])
                        self.assertEqual(seen_models['fallback'], ['phanrouter-deepseek-v4.1-flash-1017', 'phanrouter-deepseek-v4.1-flash-1017'])
                    finally:
                        budget.close()
        finally:
            p_srv.shutdown()
            p_srv.server_close()
            f_srv.shutdown()
            f_srv.server_close()

    def test_upstream_error_records_error_detail(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Bind and immediately close a port so connecting raises URLError deterministically.
            cfg = _base_config('http://127.0.0.1:1')
            budget = ModelBudget(Path(tmp), cfg)
            port = budget.start('pri-key')
            try:
                try:
                    _post_gateway(port, 't1', {'model': 'exec-model', 'max_output_tokens': 64})
                except Exception:
                    pass
                # Wait briefly for meta.json atomic write
                meta_path = Path(tmp) / 'model' / '1.meta.json'
                for _ in range(30):
                    if meta_path.is_file():
                        break
                    time.sleep(0.05)
                meta = json.loads(meta_path.read_text(encoding='utf-8'))
                self.assertEqual(meta.get('error_type'), 'URLError')
                self.assertTrue(meta.get('error_detail'))
            finally:
                budget.close()


if __name__ == '__main__':
    unittest.main()
