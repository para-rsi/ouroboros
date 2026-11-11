import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from rsi_agent import bridge, pi_bridge

ROOT = Path(__file__).resolve().parents[1]
FAKE = r'''import json,os,sys,time
from pathlib import Path
if '--version' in sys.argv:
 print('1.4.0');raise SystemExit(0)
w=Path.cwd();task=json.loads((w/'.engine/task.json').read_text());mode=task['task'].get('fixture_mode')
if sys.argv[1:3]==['mcp','list']:
 raise SystemExit(1 if mode=='mcp-failed' else 0)
assert '--print' in sys.argv and '--no-mcp' not in sys.argv
if task['task'].get('mcp_servers'):
 assert '--extension' in sys.argv and 'builtin:mcp' in sys.argv
 assert 'mcp__research__*' in sys.argv[sys.argv.index('--tools')+1]
assert not any(k.startswith('ANTHROPIC_') for k in os.environ)
assert os.environ['PI_CODING_AGENT_DIR']==str(w/'.engine/pi-home')
assert 'rsi-kaggle-ops' in sys.argv[-1]
p=w/'launch-count';n=int(p.read_text())+1 if p.exists() else 1;p.write_text(str(n))
if mode=='timeout':time.sleep(5)
if mode=='no-session':raise SystemExit(1)
sid=sys.argv[sys.argv.index('--session-id')+1]
sessions=Path(sys.argv[sys.argv.index('--session-dir')+1]);sessions.mkdir(parents=True,exist_ok=True)
session=sessions/(sid+'.jsonl')
if n>1:assert json.loads(session.read_text().splitlines()[0])['id']==sid
else:session.write_text(json.dumps({'type':'session','id':sid})+'\n')
print(json.dumps({'type':'session','id':sid}),flush=True)
(w/'candidate.csv').write_text('id,target\n1,0\n')
(w/'EXPERIMENTS.jsonl').write_text(json.dumps({'schema_version':1,'experiment_id':'fixture','status':'completed','hypothesis':'fixture only','change':'fixture only','metrics':None,'decision':'fixture only','artifacts':['candidate.csv']})+'\n')
(w/'.engine/solver-result.json').write_text(json.dumps({'status':'completed','candidate':{'path':'candidate.csv','validation':{'fixture':True}}}))
if mode=='resume' and n==1:raise SystemExit(1)
print(json.dumps({'type':'message_end','message':{'role':'assistant','stopReason':'error' if mode=='model-error' else 'stop','usage':{'input':2,'output':1}}}),flush=True)
print(json.dumps({'type':'agent_end','willRetry':False}),flush=True)
'''


class PiBridgeTests(unittest.TestCase):
    def prepare(self, root, mode=None, seconds=20):
        work = root / 'work'
        work.mkdir()
        program = root / 'fake-pi.py'
        program.write_text(FAKE)
        command = [sys.executable, str(program)]
        config = bridge.load_config(ROOT / 'skills-config.json')
        sid = bridge.fingerprint(bridge.skills_catalog(source=config['library_path']))
        fid = pi_bridge.implementation_identity()
        task = {'engine_protocol_version': 1, 'run_id': 'fixture', 'commit_id': 'fixture',
                'kaggle_url': 'synthetic-only',
                'strategy_version': pi_bridge.strategy_version(sid, fid, command, pi_bridge.PI_VERSION),
                'model': {'name': 'fixture', 'base_url': 'http://127.0.0.1:9', 'protocol': 'anthropic-messages'},
                'deadline_at': datetime.fromtimestamp(time.time() + seconds, timezone.utc).isoformat(),
                'budget': {'time_limit_seconds': seconds}, 'task': {'fixture_mode': mode}}
        if mode == 'mcp-failed':
            task['task']['mcp_servers'] = [{'serverName': 'research', 'transport': 'stdio', 'command': 'false'}]
        path = root / 'task.json'
        path.write_text(json.dumps(task))
        return work, path, command, sid, fid

    def invoke(self, root, values, resume=False):
        work, path, command, sid, fid = values
        with patch.dict(os.environ, {'KAGGLE_AUTO_API_KEY': 'FIXTURE_SECRET',
                                    'KAGGLE_AUTO_RESUME': str(int(resume))}), contextlib.redirect_stdout(io.StringIO()):
            return pi_bridge.run(path, root / 'result.json', work, command,
                                 pi_bridge.PI_VERSION, sid, fid, ROOT / 'skills-config.json')

    def test_native_completion_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            values = self.prepare(root)
            self.assertEqual(self.invoke(root, values), 0)
            self.assertEqual(self.invoke(root, values, True), 0)
            self.assertEqual((values[0] / 'launch-count').read_text(), '1')
            self.assertEqual(json.loads((root / 'result.json').read_text())['status'], 'completed')
            config = json.loads((values[0] / '.engine/pi-home/models.json').read_text())
            self.assertEqual(config['providers']['rsi-task']['apiKey'], '${KAGGLE_AUTO_API_KEY}')
            self.assertNotIn('FIXTURE_SECRET', json.dumps(config))

    def test_interrupted_resume_requires_the_persisted_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            values = self.prepare(root, 'resume')
            self.assertEqual(self.invoke(root, values), 1)
            original = json.loads((values[0] / '.engine/checkpoint.json').read_text())['session_id']
            self.assertEqual(self.invoke(root, values, True), 0)
            self.assertEqual(json.loads((values[0] / '.engine/checkpoint.json').read_text())['session_id'], original)
            self.assertEqual((values[0] / 'launch-count').read_text(), '2')

    def test_ambiguous_start_does_not_create_a_replacement_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            values = self.prepare(root, 'no-session')
            self.assertEqual(self.invoke(root, values), 1)
            self.assertEqual(self.invoke(root, values, True), 1)
            self.assertEqual((values[0] / 'launch-count').read_text(), '1')

    def test_broken_mcp_stops_before_the_model_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            values = self.prepare(root, 'mcp-failed')
            self.assertEqual(self.invoke(root, values), 1)
            self.assertFalse((values[0] / 'launch-count').exists())
            self.assertEqual(json.loads((root / 'result.json').read_text())['error']['code'], 'MCP_CONNECTION_FAILED')

    def test_error_message_cannot_be_promoted_as_completed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(self.invoke(root, self.prepare(root, 'model-error')), 1)

    def test_original_deadline_stops_the_native_process(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            values = self.prepare(root, 'timeout', seconds=.8)
            self.assertEqual(self.invoke(root, values), 1)
            self.assertEqual(json.loads((root / 'result.json').read_text())['error']['code'], 'DEADLINE_REACHED')

    def test_same_mcp_binding_exposes_all_tools_directly(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            task = {'model': {'name': 'fixture', 'base_url': 'https://provider.example'},
                    'task': {'mcp_servers': [{'serverName': 'research', 'transport': 'stdio',
                        'command': 'python', 'args': ['-m', 'rsi_agent.tools', '--serve'],
                        'toolCallTimeoutMs': 120000}]}}
            names, _ = pi_bridge.write_configuration(task, work)
            config = json.loads((work / '.engine/pi-home/mcp.json').read_text())
            self.assertEqual(names, {'research'})
            self.assertEqual(config['mcpServers']['research']['exposure'], 'direct')
            self.assertEqual(config['mcpServers']['research']['timeout'], 120)
            self.assertEqual(config['mcpServers']['research']['cwd'], str(work))

    def test_mcp_is_enabled_during_the_real_native_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            values = self.prepare(root)
            task = json.loads(values[1].read_text())
            task['task']['mcp_servers'] = [{'serverName': 'research', 'transport': 'stdio', 'command': 'python'}]
            values[1].write_text(json.dumps(task))
            self.assertEqual(self.invoke(root, values), 0)


if __name__ == '__main__':
    unittest.main()
