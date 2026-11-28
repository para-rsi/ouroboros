"""Tests for ControllerPlugin, ToolPlugin, HarnessPlugin, and white-box thin_loop E2E."""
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

from rsi_agent.bridge import read_json, write_json
from rsi_agent.director import Controller, validate
from rsi_agent.director_native import output_schema
from rsi_agent.harnesses.base import load_harness
from rsi_agent.harnesses.middlewares import (
    AntiSpinMiddleware,
    BudgetGuardMiddleware,
    CompactionMiddleware,
    MiddlewareChain,
    load_middlewares,
)
from rsi_agent.harnesses.thin_loop_runtime import run_loop
from rsi_agent.mcp_binding import prepare as prepare_mcp
from rsi_agent.plugins.plugin_api import ControllerPlugin, PluginManager
from rsi_agent.tool_plugins.base import ToolPlugin, ToolPluginRegistry, schema as tool_schema
from rsi_agent import tools as tools_mod

HOST = os.environ.get('RSI_TEST_HOST_SOURCE')


class SampleExternalControllerPlugin(ControllerPlugin):
    name = 'sample_custom_controller'
    events_seen = []

    def extend_schema(self, role, schema):
        if role == 'director':
            schema['properties']['custom_tag'] = {'type': ['string', 'null']}
            if 'custom_tag' not in schema['required']:
                schema['required'].append('custom_tag')

    def prompt_guidance(self, role, controller):
        return f'[CUSTOM_PLUGIN_GUIDANCE role={role} opt={self.options.get("tag", "default")}]'

    def on_build_director_context(self, controller, context):
        context['custom_plugin_active'] = True

    def on_tick(self, controller):
        type(self).events_seen.append('tick')


class SampleExternalToolPlugin(ToolPlugin):
    name = 'sample_custom_tool_pkg'

    def tool_schemas(self):
        return [{
            'name': 'echo_metric',
            'description': 'Custom plugin tool returning an echoed metric value.',
            'inputSchema': tool_schema({'value': {'type': 'number'}}, ['value']),
        }]

    def invoke(self, workspace, tool, args, deadline):
        return {'status': 'completed', 'echoed': args.get('value'), 'workspace': str(workspace)}


def _assert_strict(schema, path='$'):
    if not isinstance(schema, dict):
        return
    if schema.get('type') == 'object':
        assert schema.get('additionalProperties') is False, f'{path} missing additionalProperties=False'
        props = schema.get('properties') or {}
        req = schema.get('required') or []
        assert set(props.keys()) == set(req), f'{path} required mismatch: {set(props) ^ set(req)}'
        for k, v in props.items():
            _assert_strict(v, f'{path}.{k}')
    if 'items' in schema:
        _assert_strict(schema['items'], f'{path}[]')
    for branch in schema.get('anyOf') or []:
        _assert_strict(branch, f'{path}.anyOf')


def _make_sim_config(tmp, *, plugins=None):
    tmp = Path(tmp)
    for name in ('P', 'M', 'startpoint'):
        (tmp / name).mkdir(parents=True, exist_ok=True)
    (tmp / 'P/SKILL.md').write_text('# P\n')
    (tmp / 'M/INDEX.md').write_text('# M\n')
    (tmp / 'startpoint/base.txt').write_text('base\n')
    cfg = {
        'schema_version': 1,
        'condition': 'D',
        'backend': 'simulation',
        'max_executors': 2,
        'inputs': {
            'p_path': str(tmp / 'P'), 'p_version': 'p-test',
            'm_path': str(tmp / 'M'), 'm_version': 'm-test',
            'history_paths': [],
        },
        'task': {
            'question': 'test', 'hypothesis': 'h',
            'startpoint': str(tmp / 'startpoint'),
            'metrics': {'primary': 'score', 'direction': 'max'},
            'rules': ['r1'], 'boundaries': [], 'return_conditions': [],
        },
        'model': {'name': 'mock-model', 'base_url': 'http://127.0.0.1:9', 'protocol': 'responses'},
        'budget': {
            'deadline_epoch': time.time() + 600,
            'model_requests': 20, 'request_bytes': 1_000_000,
            'max_output_tokens': 4096, 'gpu_seconds': 0,
        },
        'simulation': {'decisions': {}, 'tasks': {}},
    }
    if plugins is not None:
        cfg['plugins'] = plugins
    return cfg


class ControllerPluginTests(unittest.TestCase):
    def test_ab_plugin_toggling_strips_schema_fields_and_preserves_openai_strictness(self):
        full = output_schema('director')
        _assert_strict(full)
        self.assertIn('mid_submit', full['properties'])
        task_props = full['properties']['tasks']['items']['properties']
        self.assertIn('deanchor', task_props)
        self.assertIn('inspiration_ids', task_props)
        self.assertIn('executor_tier', task_props)
        self.assertIn('family', task_props)

        minimal = output_schema('director', plugins=[])
        _assert_strict(minimal)
        self.assertNotIn('mid_submit', minimal['properties'])
        min_task = minimal['properties']['tasks']['items']['properties']
        for removed in ('deanchor', 'inspiration_ids', 'executor_tier', 'family'):
            self.assertNotIn(removed, min_task)

        exec_min = output_schema('executor', plugins=[])
        _assert_strict(exec_min)
        self.assertNotIn('family', exec_min['properties'])
        self.assertNotIn('shared_artifacts', exec_min['properties'])

        ab = output_schema('director', plugins={'deanchor_inspirations': False, 'mid_publisher': False})
        _assert_strict(ab)
        self.assertNotIn('mid_submit', ab['properties'])
        self.assertNotIn('deanchor', ab['properties']['tasks']['items']['properties'])
        self.assertIn('family', ab['properties']['tasks']['items']['properties'])
        self.assertIn('executor_tier', ab['properties']['tasks']['items']['properties'])

    def test_external_controller_plugin_loads_hooks_and_freezes_snapshot(self):
        SampleExternalControllerPlugin.events_seen.clear()
        spec = f'{SampleExternalControllerPlugin.__module__}:SampleExternalControllerPlugin'
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_sim_config(tmp, plugins={spec: {'tag': 'ablation-x'}, 'mid_publisher': False})
            ctrl = Controller(Path(tmp) / 'run', cfg)
            self.assertFalse(ctrl.plugins.has('mid_publisher'))
            self.assertTrue(ctrl.plugins.has('sample_custom_controller'))
            snap = read_json(Path(tmp) / 'run/implementation/PLUGIN_SNAPSHOT.json')
            self.assertIn('sample_custom_controller', snap['plugins'])
            self.assertNotIn('mid_publisher', snap['plugins'])
            ctrl.check_implementation()

            schema = output_schema('director', plugins=ctrl.plugins)
            _assert_strict(schema)
            self.assertIn('custom_tag', schema['properties'])

            ctx = {}
            ctrl.plugins.dispatch_hook('on_build_director_context', ctrl, ctx)
            self.assertTrue(ctx['custom_plugin_active'])
            guidance = [g for g in ctrl.plugins.dispatch_hook('prompt_guidance', 'director', ctrl) if g]
            self.assertIn('[CUSTOM_PLUGIN_GUIDANCE role=director opt=ablation-x]', guidance)
            ctrl.plugins.dispatch_hook('on_tick', ctrl)
            self.assertEqual(SampleExternalControllerPlugin.events_seen, ['tick'])

            # Tampering plugin list in snapshot is caught on resume.
            snap['plugins'].append('tampered')
            write_json(Path(tmp) / 'run/implementation/PLUGIN_SNAPSHOT.json', snap)
            with self.assertRaisesRegex(ValueError, 'Active plugins changed'):
                ctrl.check_implementation()

    def test_code_schema_prompt_triple_isolation_across_all_six_plugins(self):
        """Disabling a plugin removes its Code, Schema, AND Role-Prompt guidance cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # 1. Full plugins + MID enabled -> all 6 plugins' prompt guidance present
            cfg_full = _make_sim_config(tmp / 'full')
            cfg_full['mid_submissions'] = {'enabled': True, 'mode': 'fixed', 'daily_limit': 5, 'competition': 'c1'}
            cfg_full['executor_tiers'] = {'standard': {'name': 'std-m'}, 'frontier': {'name': 'frt-m'}}
            cfg_full['simulation'] = {
                'decisions': {'0': {'output': {'id': 'd0', 'action': 'wait', 'based_on_revision': 0, 'reason': 'ok', 'evidence_refs': []}}},
                'tasks': {'t1': {'output': {'schema_version': 1, 'task_id': 't1', 'status': 'completed',
                                            'conclusion': 'ok', 'reason': 'ok', 'evidence_level': 'local',
                                            'evaluation': {'config': {'m': 1}, 'results': {'score': 1.0}},
                                            'negative_findings': [], 'artifacts': [], 'raw_records': [], 'candidate': None}}},
            }
            c_full = Controller(tmp / 'full/run', cfg_full)
            c_full.start_director()
            c_full.dispatch({
                'id': 't1', 'question': 'q', 'hypothesis': 'h', 'startpoint': str(tmp / 'full/startpoint'),
                'metrics': {'primary': 'score', 'direction': 'max'}, 'rules': ['r'],
                'budget': {'seconds': 60}, 'return_conditions': [], 'boundaries': [],
            })
            c_full.start_pending()
            for proc in c_full.processes.values():
                proc.wait(timeout=5)
            d_prompt_full = read_json(tmp / 'full/run/native/director-0/SPEC.json')['prompt']
            e_prompt_full = read_json(tmp / 'full/run/native/t1/SPEC.json')['prompt']
            for kw in ('executor_tier', 'children_count', 'deanchor=true', 'inspiration_ids', 'mid_submit'):
                self.assertIn(kw, d_prompt_full)
            for kw in ('family', 'deanchor=true', 'inspirations', 'stage_mid', 'shared_cache', 'output_length'):
                self.assertIn(kw, e_prompt_full)

            # 2. Zero plugins -> ZERO plugin keywords in rendered prompts or schemas
            cfg_min = _make_sim_config(tmp / 'min', plugins=[])
            cfg_min['simulation'] = cfg_full['simulation']
            c_min = Controller(tmp / 'min/run', cfg_min)
            c_min.start_director()
            c_min.dispatch({
                'id': 't1', 'question': 'q', 'hypothesis': 'h', 'startpoint': str(tmp / 'min/startpoint'),
                'metrics': {'primary': 'score', 'direction': 'max'}, 'rules': ['r'],
                'budget': {'seconds': 60}, 'return_conditions': [], 'boundaries': [],
            })
            c_min.start_pending()
            for proc in c_min.processes.values():
                proc.wait(timeout=5)
            d_prompt_min = read_json(tmp / 'min/run/native/director-0/SPEC.json')['prompt']
            e_prompt_min = read_json(tmp / 'min/run/native/t1/SPEC.json')['prompt']
            for kw in ('executor_tier', 'children_count', 'deanchor=true', 'inspiration_ids', 'mid_submit'):
                self.assertNotIn(kw, d_prompt_min)
            for kw in ('deanchor=true', 'inspirations', 'stage_mid', 'shared_cache', 'shared_artifacts', 'output_length'):
                self.assertNotIn(kw, e_prompt_min)

            # 3. Selective ablation: disable deanchor_inspirations + mid_publisher only
            cfg_ab = _make_sim_config(tmp / 'ab', plugins={'deanchor_inspirations': False, 'mid_publisher': False})
            cfg_ab['simulation'] = cfg_full['simulation']
            c_ab = Controller(tmp / 'ab/run', cfg_ab)
            c_ab.start_director()
            c_ab.dispatch({
                'id': 't1', 'question': 'q', 'hypothesis': 'h', 'startpoint': str(tmp / 'ab/startpoint'),
                'metrics': {'primary': 'score', 'direction': 'max'}, 'rules': ['r'],
                'budget': {'seconds': 60}, 'return_conditions': [], 'boundaries': [],
            })
            c_ab.start_pending()
            for proc in c_ab.processes.values():
                proc.wait(timeout=5)
            d_prompt_ab = read_json(tmp / 'ab/run/native/director-0/SPEC.json')['prompt']
            e_prompt_ab = read_json(tmp / 'ab/run/native/t1/SPEC.json')['prompt']
            self.assertNotIn('deanchor=true', d_prompt_ab)
            self.assertNotIn('mid_submit', d_prompt_ab)
            self.assertIn('children_count', d_prompt_ab)
            self.assertIn('executor_tier', d_prompt_ab)
            self.assertNotIn('deanchor=true', e_prompt_ab)
            self.assertNotIn('stage_mid', e_prompt_ab)
            self.assertIn('shared_cache', e_prompt_ab)
            self.assertIn('output_length', e_prompt_ab)


class ToolPluginTests(unittest.TestCase):
    def test_custom_tool_plugin_registers_in_mcp_binding_and_invokes(self):
        spec = f'{SampleExternalToolPlugin.__module__}:SampleExternalToolPlugin'
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / 'ws'
            ws.mkdir()
            cfg = {
                'mcp': {
                    'required': True,
                    'tool_capabilities': ['echo_metric', 'mid_status'],
                    'tool_plugins': [spec],
                    'binding': {'gpu_mib': 0},
                },
                'native': {'python': sys.executable},
            }
            out = prepare_mcp(ws, cfg, time.time() + 300, str(tmp))
            self.assertEqual(out['mcp']['required_servers'], ['research'])
            listed = [t['name'] for t in tools_mod.available(ws)]
            self.assertEqual(set(listed), {'echo_metric', 'mid_status'})
            res = tools_mod.request(ws, 'echo_metric', {'value': 42.5})
            self.assertEqual(res['status'], 'completed')
            self.assertEqual(res['echoed'], 42.5)


class MiddlewareTests(unittest.TestCase):
    def test_compaction_preserves_metrics_paths_and_tool_alignment(self):
        mw = CompactionMiddleware({'threshold_tokens': 100, 'keep_recent': 2})
        messages = [
            {'role': 'user', 'content': 'Solve task with startpoint train.py'},
            {'role': 'assistant', 'content': 'Running baseline', 'tool_calls': [{'id': 'c1', 'name': 'bash', 'arguments': {'command': 'python train.py'}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'name': 'bash', 'content': 'dev_score: 0.875 saved sub.csv'},
            {'role': 'assistant', 'content': 'Trying v2', 'tool_calls': [{'id': 'c2', 'name': 'bash', 'arguments': {'command': 'python train_v2.py'}}]},
            {'role': 'tool', 'tool_call_id': 'c2', 'name': 'bash', 'content': '{"is_error": true, "error": "OOM on batch 64"}'},
            {'role': 'assistant', 'content': 'Latest step', 'tool_calls': [{'id': 'c3', 'name': 'read_file', 'arguments': {'path': 'train.py'}}]},
            {'role': 'tool', 'tool_call_id': 'c3', 'name': 'read_file', 'content': 'print("ok")'},
        ]
        state = {'last_input_tokens': 200}
        compacted = mw.before_model(state, messages)
        self.assertEqual(state['compactions'], 1)
        self.assertEqual(compacted[0], messages[0])
        self.assertIn('[COMPACTION_DIGEST]', compacted[1]['content'])
        self.assertIn('dev_score: 0.875', compacted[1]['content'])
        self.assertIn('sub.csv', compacted[1]['content'])
        self.assertIn('OOM on batch 64', compacted[1]['content'])
        # Never orphans a tool message at boundary of tail
        self.assertNotEqual(compacted[2]['role'], 'tool')

    def test_anti_spin_blocks_repeated_identical_calls_and_hints_gpu_wait(self):
        mw = AntiSpinMiddleware({'max_identical': 2})
        state = {}
        args = {'id': 'r1', 'job_id': 'j1', 'action': 'status'}
        for _ in range(2):
            ok, ov = mw.before_tool(state, 'mcp__research__gpu_control', args)
            self.assertTrue(ok)
            self.assertIsNone(ov)
            res = mw.after_tool(state, 'mcp__research__gpu_control', args, {'status': 'running'})
            self.assertIn('_middleware_hint', res)
        ok, ov = mw.before_tool(state, 'mcp__research__gpu_control', args)
        self.assertFalse(ok)
        self.assertEqual(ov['error'], 'anti_spin_blocked')
        self.assertIn('wait_seconds', ov['message'])
        self.assertEqual(state['spin_blocks'], 1)

    def test_budget_guard_injects_once_near_deadline(self):
        mw = BudgetGuardMiddleware({'wrap_up_seconds': 60, 'wrap_up_turns': 2})
        msgs = [{'role': 'user', 'content': 'go'}]
        state = {'turn': 1, 'max_turns': 10, 'deadline_epoch': time.time() + 30}
        out1 = mw.before_model(state, msgs)
        self.assertEqual(len(out1), 2)
        self.assertIn('[BUDGET_GUARD]', out1[1]['content'])
        out2 = mw.before_model(state, out1)
        self.assertEqual(len(out2), 2)  # fires only once

    def test_budget_guard_scales_wrap_up_window_for_short_runs(self):
        mw = BudgetGuardMiddleware({'wrap_up_seconds': 90, 'wrap_up_turns': 2})
        msgs = [{'role': 'user', 'content': 'go'}]
        now = time.time()
        # 120s total run with 85s remaining -> 25% cap = 30s, so do not fire early
        state = {'turn': 1, 'max_turns': 8, 'started_epoch': now - 35, 'deadline_epoch': now + 85}
        self.assertEqual(len(mw.before_model(state, msgs)), 1)
        # With 20s remaining in the same 120s run (<= 30s cap) -> fires
        state['started_epoch'] = now - 100
        state['deadline_epoch'] = now + 20
        out = mw.before_model(state, msgs)
        self.assertEqual(len(out), 2)
        self.assertIn('[BUDGET_GUARD]', out[1]['content'])


def _start_mock_server(handler_fn):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            length = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(length))
            status, payload = handler_fn(self.path, body)
            raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


class ThinLoopRuntimeTests(unittest.TestCase):
    def test_responses_protocol_tools_and_session_resume(self):
        step = {'n': 0}
        seen_inputs = []

        def mock_responses(path, body):
            self.assertEqual(path, '/v1/responses')
            seen_inputs.append(body['input'])
            step['n'] += 1
            if step['n'] == 1:
                return 200, {
                    'model': 'mock-gpt',
                    'status': 'completed',
                    'usage': {'input_tokens': 120, 'output_tokens': 40},
                    'output': [{
                        'type': 'function_call',
                        'call_id': 'fc_1',
                        'name': 'write_file',
                        'arguments': json.dumps({'path': 'pred.csv', 'content': 'id,y\n1,0.9\n'}),
                    }],
                }
            if step['n'] == 2:
                return 200, {
                    'model': 'mock-gpt',
                    'status': 'completed',
                    'usage': {'input_tokens': 180, 'output_tokens': 60},
                    'output': [{
                        'type': 'function_call',
                        'call_id': 'fc_2',
                        'name': 'submit_final_output',
                        'arguments': json.dumps({'status': 'completed', 'score': 0.9}),
                    }],
                }
            # Resume turn sees prior history + new prompt
            return 200, {
                'model': 'mock-gpt',
                'status': 'completed',
                'usage': {'input_tokens': 240, 'output_tokens': 50},
                'output': [{
                    'type': 'function_call',
                    'call_id': 'fc_3',
                    'name': 'submit_final_output',
                    'arguments': json.dumps({'status': 'completed', 'score': 0.95}),
                }],
            }

        server, port = _start_mock_server(mock_responses)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp) / 'ws'
                ws.mkdir()
                out_file = ws / 'RETURN.json'
                spec = {
                    'workspace': str(ws),
                    'session': 'sess-1',
                    'resume': False,
                    'model': 'mock-gpt',
                    'protocol': 'responses',
                    'base_url': f'http://127.0.0.1:{port}',
                    'max_output_tokens': 1024,
                    'max_turns': 8,
                    'tools': 'Read,Edit,Bash',
                    'json_schema': {'type': 'object', 'properties': {'status': {'type': 'string'}, 'score': {'type': 'number'}}, 'required': ['status', 'score']},
                    'output_path': str(out_file),
                    'deadline_epoch': time.time() + 60,
                }
                rc = run_loop(spec, 'Produce pred.csv')
                self.assertEqual(rc, 0)
                self.assertEqual((ws / 'pred.csv').read_text(), 'id,y\n1,0.9\n')
                self.assertEqual(read_json(out_file), {'status': 'completed', 'score': 0.9})

                # Resume preserves history
                rc2 = run_loop({**spec, 'resume': True}, 'Improve score')
                self.assertEqual(rc2, 0)
                self.assertEqual(read_json(out_file), {'status': 'completed', 'score': 0.95})
                self.assertTrue(any(isinstance(x, dict) and x.get('content') == 'Improve score' for x in seen_inputs[-1]))
                self.assertGreater(len(seen_inputs[-1]), 3)
        finally:
            server.shutdown()
            server.server_close()

    def test_responses_strict_false_reasoning_roundtrip_and_transient_502_retry(self):
        calls = {'n': 0}
        seen_payloads = []

        def mock_flaky(path, body):
            calls['n'] += 1
            seen_payloads.append(body)
            if calls['n'] == 1:
                # Verify tools explicitly opt out of strict coercion
                self.assertTrue(all(t.get('strict') is False for t in body['tools']))
                return 200, {
                    'model': 'mock-astra',
                    'status': 'completed',
                    'usage': {'input_tokens': 100, 'output_tokens': 30},
                    'output': [
                        {'type': 'reasoning', 'id': 'rs_1', 'summary': [{'type': 'summary_text', 'text': 'thinking'}]},
                        {'type': 'function_call', 'call_id': 'c1', 'name': 'write_file',
                         'arguments': json.dumps({'path': 'x.txt', 'content': 'ok'})},
                    ],
                }
            if calls['n'] == 2:
                return 502, {'error': 'Bad Gateway'}
            # Retry #3 succeeds and carries reasoning item back in input
            self.assertTrue(any(isinstance(i, dict) and i.get('type') == 'reasoning' and i.get('id') == 'rs_1' for i in body['input']))
            return 200, {
                'model': 'mock-astra',
                'status': 'completed',
                'usage': {'input_tokens': 140, 'output_tokens': 40},
                'output': [{
                    'type': 'function_call', 'call_id': 'c2', 'name': 'submit_final_output',
                    'arguments': json.dumps({'ok': True}),
                }],
            }

        server, port = _start_mock_server(mock_flaky)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp) / 'ws'
                ws.mkdir()
                out_file = ws / 'OUT.json'
                spec = {
                    'workspace': str(ws),
                    'session': 'sess-retry',
                    'resume': False,
                    'model': 'mock-astra',
                    'protocol': 'responses',
                    'base_url': f'http://127.0.0.1:{port}',
                    'max_output_tokens': 512,
                    'max_turns': 5,
                    'tools': 'Read,Edit,Bash',
                    'json_schema': {'type': 'object', 'properties': {'ok': {'type': 'boolean'}}, 'required': ['ok']},
                    'output_path': str(out_file),
                    'deadline_epoch': time.time() + 30,
                    'transport_retries': 2,
                }
                rc = run_loop(spec, 'Write x.txt and submit')
                self.assertEqual(rc, 0)
                self.assertEqual(calls['n'], 3)
                self.assertEqual(read_json(out_file), {'ok': True})
        finally:
            server.shutdown()
            server.server_close()

    def test_responses_and_messages_sse_streaming_parsing(self):
        from rsi_agent.harnesses.thin_loop_runtime import _parse_json_or_sse

        resp_sse = (
            'event: response.created\n'
            'data: {"type":"response.created","response":{"id":"r1","status":"in_progress"}}\n\n'
            'event: response.completed\n'
            'data: {"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-astra","status":"completed",'
            '"output":[{"type":"function_call","call_id":"c1","name":"submit_final_output","arguments":"{\\"ok\\":true}"}],'
            '"usage":{"input_tokens":50,"output_tokens":12}}}\n\n'
        ).encode('utf-8')
        parsed_resp = _parse_json_or_sse(resp_sse)
        self.assertEqual(parsed_resp['model'], 'gpt-6.2-astra')
        self.assertEqual(parsed_resp['output'][0]['name'], 'submit_final_output')

        msg_sse = (
            'event: message_start\n'
            'data: {"type":"message_start","message":{"model":"deepseek-v4-1-flash-261017","usage":{"input_tokens":40}}}\n\n'
            'event: content_block_start\n'
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu1","name":"ping","input":{}}}\n\n'
            'event: content_block_delta\n'
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\": 7}"}}\n\n'
            'event: content_block_stop\n'
            'data: {"type":"content_block_stop","index":0}\n\n'
            'event: message_delta\n'
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}\n\n'
        ).encode('utf-8')
        parsed_msg = _parse_json_or_sse(msg_sse)
        self.assertEqual(parsed_msg['model'], 'deepseek-v4-1-flash-261017')
        self.assertEqual(parsed_msg['stop_reason'], 'tool_use')
        self.assertEqual(parsed_msg['content'][0]['input'], {'x': 7})
        self.assertEqual(parsed_msg['usage']['output_tokens'], 9)

    def test_messages_protocol_with_real_stdio_mcp_server(self):
        step = {'n': 0}
        mcp_observed = {}

        def mock_messages(path, body):
            self.assertEqual(path, '/v1/messages')
            step['n'] += 1
            if step['n'] == 1:
                tool_names = [t['name'] for t in body['tools']]
                self.assertIn('mcp__research__mid_status', tool_names)
                return 200, {
                    'model': 'mock-claude',
                    'stop_reason': 'tool_use',
                    'usage': {'input_tokens': 100, 'output_tokens': 30},
                    'content': [{
                        'type': 'tool_use', 'id': 'tu_1',
                        'name': 'mcp__research__mid_status', 'input': {},
                    }],
                }
            # Inspect tool_result returned from real stdio MCP server
            last_msg = body['messages'][-1]
            mcp_observed['raw'] = last_msg['content'][0]['content']
            return 200, {
                'model': 'mock-claude',
                'stop_reason': 'tool_use',
                'usage': {'input_tokens': 150, 'output_tokens': 40},
                'content': [{
                    'type': 'tool_use', 'id': 'tu_2',
                    'name': 'submit_final_output',
                    'input': {'ok': True, 'mid': json.loads(mcp_observed['raw'])},
                }],
            }

        server, port = _start_mock_server(mock_messages)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp) / 'ws'
                ws.mkdir()
                write_json(ws / 'control/JOB.json', {'max_mid': 2})
                mcp_res = prepare_mcp(ws, {
                    'mcp': {'required': True, 'tool_capabilities': ['mid_status'], 'binding': {'gpu_mib': 0}},
                }, time.time() + 120, str(tmp))
                out_file = ws / 'OUT.json'
                spec = {
                    'workspace': str(ws),
                    'session': 'sess-msg',
                    'resume': False,
                    'model': 'mock-claude',
                    'protocol': 'messages',
                    'base_url': f'http://127.0.0.1:{port}',
                    'max_output_tokens': 1024,
                    'max_turns': 6,
                    'tools': 'Read,Bash',
                    'json_schema': {'type': 'object', 'properties': {'ok': {'type': 'boolean'}, 'mid': {'type': 'object'}}, 'required': ['ok', 'mid']},
                    'output_path': str(out_file),
                    'mcp_config_path': mcp_res['mcp']['config_path'],
                    'required_servers': mcp_res['mcp']['required_servers'],
                    'deadline_epoch': time.time() + 60,
                }
                rc = run_loop(spec, 'Check mid_status via MCP')
                self.assertEqual(rc, 0)
                doc = read_json(out_file)
                self.assertTrue(doc['ok'])
                self.assertEqual(doc['mid']['max_mid'], 2)
        finally:
            server.shutdown()
            server.server_close()

    @unittest.skipUnless(HOST, 'Set RSI_TEST_HOST_SOURCE for real Host namespace thin_loop E2E')
    def test_full_director_executor_e2e_in_real_host_namespace_with_thin_loop(self):
        """End-to-end Director + Executor run using thin_loop inside real unshare namespace."""
        state_holder = {'exec_calls': 0, 'dir_calls': 0}

        def mock_upstream(path, body):
            self.assertEqual(path, '/v1/responses')
            text = json.dumps(body['input'], ensure_ascii=False)
            # Detect whether this request is from Director or Executor via prompt content
            if 'director-executor-' in text and '/ Director' in text:
                state_holder['dir_calls'] += 1
                if state_holder['dir_calls'] == 1:
                    # Extract startpoint path from the JSON context line at the end of prompt
                    startpoint = None
                    for item in body['input']:
                        c = item.get('content', '')
                        if isinstance(c, str) and '"startpoint"' in c:
                            for line in reversed(c.splitlines()):
                                line = line.strip()
                                if line.startswith('{') and '"inputs"' in line:
                                    parsed = json.loads(line)
                                    startpoint = parsed['inputs']['startpoint']
                                    break
                    decision = {
                        'id': 'd-1',
                        'action': 'dispatch',
                        'based_on_revision': 0,
                        'reason': 'Launch first thin_loop line',
                        'evidence_refs': ['inputs/manifest.json'],
                        'directions': [{
                            'id': 'dir-1', 'hypothesis': 'produce cand.txt',
                            'expected_gain': '+1', 'estimated_cost': 'low', 'evidence_refs': ['startpoint'],
                        }],
                        'tasks': [{
                            'id': 't1',
                            'question': 'Write cand.txt',
                            'hypothesis': 'cand.txt beats baseline',
                            'startpoint': startpoint,
                            'metrics': {'primary': 'score', 'direction': 'max', 'threshold_reference': 0.5},
                            'rules': ['r1'],
                            'budget': {'seconds': 60, 'gpu_seconds': 0, 'api_usd_limit': None, 'model_requests': None, 'request_bytes': None},
                            'return_conditions': ['return cand.txt'],
                            'boundaries': [],
                            'followup_candidate_id': None,
                            'line_id': 'line-1',
                            'executor_tier': None,
                            'family': 'thin-fam',
                            'deanchor': False,
                            'inspiration_ids': [],
                        }],
                        'task_ids': [],
                        'candidate': None,
                        'idle_rationale': None,
                        'notes_delta': [],
                        'research_requests': [],
                    }
                    return 200, {
                        'model': 'mock-thin-model', 'status': 'completed',
                        'usage': {'input_tokens': 200, 'output_tokens': 80},
                        'output': [{'type': 'function_call', 'call_id': 'd_call_1',
                                    'name': 'submit_final_output', 'arguments': json.dumps(decision)}],
                    }
                # Second Director invocation: finish with returned candidate!
                cand_path = None
                rev = 1
                for item in body['input']:
                    c = item.get('content', '')
                    if isinstance(c, str) and '"candidate_pool"' in c:
                        for line in reversed(c.splitlines()):
                            line = line.strip()
                            if line.startswith('{') and '"candidate_pool"' in line:
                                parsed = json.loads(line)
                                rev = parsed['revision']
                                cand_path = parsed['candidate_pool'][0]['candidate']['path']
                                break
                decision = {
                    'id': 'd-2',
                    'action': 'finish',
                    'based_on_revision': rev,
                    'reason': 'Select verified thin_loop candidate',
                    'evidence_refs': [cand_path],
                    'directions': [],
                    'tasks': [],
                    'task_ids': [],
                    'candidate': {'task_id': 't1', 'path': cand_path},
                    'idle_rationale': None,
                    'notes_delta': [],
                    'research_requests': [],
                }
                return 200, {
                    'model': 'mock-thin-model', 'status': 'completed',
                    'usage': {'input_tokens': 220, 'output_tokens': 60},
                    'output': [{'type': 'function_call', 'call_id': 'd_call_2',
                                'name': 'submit_final_output', 'arguments': json.dumps(decision)}],
                }
            # Executor turns
            state_holder['exec_calls'] += 1
            if state_holder['exec_calls'] == 1:
                return 200, {
                    'model': 'mock-thin-model', 'status': 'completed',
                    'usage': {'input_tokens': 180, 'output_tokens': 50},
                    'output': [{'type': 'function_call', 'call_id': 'e_call_1',
                                'name': 'write_file',
                                'arguments': json.dumps({'path': 'cand.txt', 'content': 'thin-loop-artifact\n'})}],
                }
            ret = {
                'schema_version': 1, 'task_id': 't1', 'action': 'finish', 'status': 'completed',
                'conclusion': 'Wrote cand.txt inside isolated namespace via thin_loop',
                'reason': 'done', 'evidence_level': 'local',
                'evaluation': {'config': {'metric': 'score', 'mode': 'max', 'notes': 'smoke'},
                               'results': {'dev_score': 0.99, 'summary': 'ok'}},
                'negative_findings': [], 'artifacts': ['cand.txt'], 'raw_records': [],
                'route_reviews': [], 'next_plan': None, 'plan_outcome': None,
                'candidate': {'path': 'cand.txt', 'delivery_path': None},
                'env_facts': None,
                'shared_artifacts': [], 'family': 'thin-fam',
            }
            return 200, {
                'model': 'mock-thin-model', 'status': 'completed',
                'usage': {'input_tokens': 200, 'output_tokens': 90},
                'output': [{'type': 'function_call', 'call_id': 'e_call_2',
                            'name': 'submit_final_output', 'arguments': json.dumps(ret)}],
            }

        server, port = _start_mock_server(mock_upstream)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                for d in ('P', 'M', 'startpoint', 'preflight-ws/control'):
                    (tmp / d).mkdir(parents=True, exist_ok=True)
                (tmp / 'P/SKILL.md').write_text('# P\n')
                (tmp / 'M/INDEX.md').write_text('# M\n')
                (tmp / 'startpoint/seed.txt').write_text('seed\n')
                deadline = time.time() + 90
                cfg = {
                    'schema_version': 1,
                    'condition': 'D',
                    'backend': 'native',
                    'authorization_ref': 'unit-test-thin-loop',
                    'max_executors': 1,
                    'research_stop_policy': 'fixed-deadline',
                    'delivery_reserve_seconds': 5,
                    'closeout': {'seconds': 5},
                    'plugins': {'mid_publisher': False},
                    'inputs': {
                        'p_path': str(tmp / 'P'), 'p_version': 'p1',
                        'm_path': str(tmp / 'M'), 'm_version': 'm1',
                        'history_paths': [],
                    },
                    'task': {
                        'question': 'E2E thin_loop', 'hypothesis': 'h',
                        'startpoint': str(tmp / 'startpoint'),
                        'metrics': {'primary': 'score', 'direction': 'max'},
                        'rules': ['r1'], 'boundaries': [], 'return_conditions': [],
                    },
                    'model': {'name': 'mock-thin-model', 'base_url': f'http://127.0.0.1:{port}', 'protocol': 'responses'},
                    'native': {
                        'executor': 'thin_loop',
                        'host_source': HOST,
                        'host_python': sys.executable,
                        'python': sys.executable,
                        'python_bin': str(Path(sys.executable).parent),
                        'threads': 1,
                        'memory_gib': 2,
                        'cpu_slot': None,
                        'max_turns': 6,
                    },
                    'budget': {
                        'deadline_epoch': deadline,
                        'model_requests': None, 'request_bytes': None,
                        'max_output_tokens': 2048, 'gpu_seconds': 0,
                    },
                }
                cfg_path = tmp / 'CONFIG.json'
                pf_path = tmp / 'PREFLIGHT.json'
                write_json(cfg_path, cfg)
                # Run real Host preflight with --native-probe for executor=thin_loop!
                pf_proc = subprocess.run(
                    [sys.executable, '-B', str(Path(HOST) / 'rsi-host'), 'check',
                     '--preflight', str(cfg_path), '--workspace', str(tmp / 'preflight-ws'),
                     '--native-probe', '--output', str(pf_path)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(pf_proc.returncode, 0, pf_proc.stderr + pf_proc.stdout)
                cfg['preflight_path'] = str(pf_path)
                # Switch to agent-decides? No, native enforces fixed-deadline; set delivery_reserve_seconds=85 so closeout triggers immediately after task returns!
                # Wait: finish during research saves checkpoint; let's keep deadline short enough or check saved_selection -> closeout promotes saved_selection!
                run_dir = tmp / 'run'
                old_key = os.environ.get('KAGGLE_AUTO_API_KEY')
                os.environ['KAGGLE_AUTO_API_KEY'] = 'test-secret-key'
                try:
                    # Override deadline to research_window=12s + closeout=5s so closeout finishes fast after Director checkpoints
                    cfg['budget']['deadline_epoch'] = time.time() + 18
                    cfg['delivery_reserve_seconds'] = 8
                    cfg['closeout'] = {'seconds': 8}
                    write_json(cfg_path, cfg)
                    subprocess.run(
                        [sys.executable, '-B', str(Path(HOST) / 'rsi-host'), 'check',
                         '--preflight', str(cfg_path), '--workspace', str(tmp / 'preflight-ws'),
                         '--native-probe', '--output', str(pf_path)],
                        capture_output=True, text=True, check=True,
                    )
                    ctrl = Controller(run_dir, cfg)
                    ctrl.run()
                finally:
                    if old_key is None:
                        os.environ.pop('KAGGLE_AUTO_API_KEY', None)
                    else:
                        os.environ['KAGGLE_AUTO_API_KEY'] = old_key
                result = read_json(run_dir / 'RESULT.json')
                cost = read_json(run_dir / 'COST.json')
                self.assertEqual(result['status'], 'completed', json.dumps(result, indent=2))
                self.assertTrue((run_dir / result['candidate']['path']).read_text().startswith('thin-loop-artifact'))
                self.assertGreaterEqual(cost['model_requests'], 4)
                self.assertGreater(cost['input_tokens'], 0)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    unittest.main()
