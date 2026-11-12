"""Pinned real CLI and actual Host resource service, localhost model driver only."""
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
import uuid
from contextlib import nullcontext

from rsi_agent.bridge import read_json, write_json
from rsi_agent.mcp_binding import prepare

HOST = os.environ.get('RSI_TEST_HOST_SOURCE', '')
CLAUDE = os.environ.get('RSI_TEST_CLAUDE', '')


def send_tool(handler, model, name, arguments):
    rows = [('message_start', {'type': 'message_start', 'message': {'id': uuid.uuid4().hex, 'type': 'message',
        'role': 'assistant', 'content': [], 'model': 'synthetic-local-provider', 'stop_reason': None, 'stop_sequence': None,
        'usage': {'input_tokens': 1, 'output_tokens': 0}}}),
        ('content_block_start', {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'tool_use', 'id': uuid.uuid4().hex, 'name': name, 'input': {}}}),
        ('content_block_delta', {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(arguments)}}),
        ('content_block_stop', {'type': 'content_block_stop', 'index': 0}),
        ('message_delta', {'type': 'message_delta', 'delta': {'stop_reason': 'tool_use', 'stop_sequence': None}, 'usage': {'output_tokens': 1}}),
        ('message_stop', {'type': 'message_stop'})]
    handler.send_response(200)
    handler.send_header('Content-Type', 'text/event-stream')
    handler.end_headers()
    for name, value in rows:
        handler.wfile.write(('event: ' + name + '\ndata: ' + json.dumps(value) + '\n\n').encode())
    handler.wfile.flush()


@unittest.skipUnless(HOST and CLAUDE, 'Set RSI_TEST_HOST_SOURCE and RSI_TEST_CLAUDE for actual MCP integration')
class MCPNativeTests(unittest.TestCase):
    def test_actual_cli_discovers_and_calls_existing_resource_mcp(self):
        output = os.environ.get('RSI_MCP_TEST_OUTPUT')
        if output:Path(output).mkdir(parents=True,exist_ok=False)
        with nullcontext(output) if output else tempfile.TemporaryDirectory() as folder:
            root = Path(folder);work = root / 'workspace';work.mkdir()
            registry = root / 'registry.json'
            write_json(registry, {'roots': [], 'assets': [], 'hosts': {}, 'shared_roots': []})
            deadline = time.time()+35
            config = {'mcp': {'required': True, 'tool_capabilities': ['resources'],
                'resource_registry': str(registry), 'resource_service_python': sys.executable}}
            binding = prepare(work, config, deadline, HOST)
            records = []

            class Provider(BaseHTTPRequestHandler):
                def log_message(self, *_):pass
                def do_POST(self):
                    request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    records.append(request)
                    names = [t.get('name') for t in request.get('tools', [])]
                    if len(records)==1 and 'mcp__research__resources' in names:
                        send_tool(self, request['model'], 'mcp__research__resources', {'action': 'list'})
                    else:
                        send_tool(self, request['model'], 'StructuredOutput', {'id': 'fixture', 'based_on_revision': 0,
                            'action': 'finish', 'reason': 'Synthetic MCP transport only', 'evidence_refs': [], 'candidate': None})

            server = ThreadingHTTPServer(('127.0.0.1',0),Provider)
            threading.Thread(target=server.serve_forever,daemon=True).start()
            self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
            spec = {'backend':'native','owner':'fixture-mcp','role':'director','workspace':str(work),'evidence':str(root/'native'),
                'output':str(work/'DECISION.json'),'session':str(uuid.uuid4()),'model':'deepseek-v4.1-flash-1017',
                'native':{'host_source':HOST,'claude':CLAUDE,'python':sys.executable},'prompt':'Synthetic MCP wiring fixture only.',
                'gateway_port':server.server_port,'max_output_tokens':256,'deadline_epoch':deadline,'readonly':[],**binding}
            path=root/'SPEC.json';write_json(path,spec)
            result=subprocess.run([sys.executable,'-m','rsi_agent.director_native',str(path)],capture_output=True,timeout=45)
            self.assertEqual(result.returncode,0,(result.stderr,(root/'native/stderr.log').read_text() if (root/'native/stderr.log').exists() else (root/'native/EXIT.json').read_text()))
            self.assertIn('mcp__research__resources',[t['name'] for t in records[0]['tools']],records[0]['tools'])
            tool_results=[x for r in records for m in r['messages'] for x in (m.get('content',[]) if isinstance(m.get('content'),list) else []) if isinstance(x,dict) and x.get('type')=='tool_result']
            self.assertTrue(tool_results)
            self.assertFalse(tool_results[-1].get('is_error'),tool_results[-1])
            response=read_json(work/'RESOURCE_RESPONSE.json')
            self.assertEqual(response['status'],'ready')
            self.assertIn('assets',response['result'])
            self.assertEqual(read_json(root/'native/EXIT.json')['required_mcp'],['research'])
            self.assertEqual(read_json(work/'artifacts/resources/service.json')['status'],'stopped')


if __name__=='__main__':unittest.main()
