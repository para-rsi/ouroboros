"""Offline protocol tests: fake native agent, no model or platform calls."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / 'integrations/kaggle-auto/bridge.py'
spec = importlib.util.spec_from_file_location('rsi_bridge', BRIDGE)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)

FAKE = '''#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path
work = Path.cwd()
engine = work / '.engine'
assert os.environ['ANTHROPIC_API_KEY'] == 'synthetic-run-key'
assert os.environ['ANTHROPIC_BASE_URL'] == 'http://127.0.0.1:9'
assert os.environ['ANTHROPIC_DEFAULT_HAIKU_MODEL'] == 'synthetic-model'
assert 'KAGGLE_AUTO_REQUEST' not in os.environ
assert 'ANTHROPIC_AUTH_TOKEN' not in os.environ
assert '--bare' in sys.argv
assert (engine / 'frozen/skills/rsi-agent/references/research.md').is_file()
assert (engine / 'frozen/memory/INDEX.md').is_file()
with (engine / 'calls.jsonl').open('a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
n = len((engine / 'calls.jsonl').read_text().splitlines())
mode = (work / 'mode').read_text()
if mode == 'transport-once' and n == 1:
    print(json.dumps({'type':'result','subtype':'success','is_error':True,
                      'result':'API Error: Connection dropped (ECONNRESET)'}),flush=True)
    sys.exit(1)
if mode.startswith('mcp-'):
    cfg = json.loads(Path(sys.argv[sys.argv.index('--mcp-config')+1]).read_text())
    assert cfg['mcpServers']['research']['command'] == '/synthetic/python'
    print(json.dumps({'type':'system','subtype':'init','mcp_servers':[{'name':'research','status':'connected' if mode=='mcp-ok' else 'failed'}]}),flush=True)
if mode == 'shared':
    helper = engine / 'frozen/library/.rsi-runtime.py'
    assert (engine / 'frozen/library/rsi-kaggle-ops/scripts/discover.py').is_file()
    assert not (engine / 'frozen/library/rsi-agent').exists()
    subprocess.run([sys.executable, str(helper), 'read', 'rsi-kaggle-ops',
                    '--events', str(engine / 'skill-events.jsonl'), '--scope', 'agent'], check=True,
                   stdout=subprocess.DEVNULL)
if mode == 'fail429':
    print('429 rate limited synthetic-run-key')
    sys.exit(1)
if mode == 'quota':
    print(json.dumps({'type':'result','error':{'code':'insufficient_quota'},
                      'usage':{'input_tokens':123,'output_tokens':45}}))
    sys.exit(1)
candidate = {'type':'file','path':'prediction.csv',
             'validation':{'fixture':'synthetic protocol test'}}
(work / 'prediction.csv').write_text('id,target\\n0,' + ('2' if mode.startswith('fixed') and n > 1 else '1') + '\\n')
if mode == 'notebook':
    candidate = {'type':'notebook','operation_id':'synthetic-debug',
                 'filename':'submission.csv','validation':{'debug':'COMPLETE'}}
with (work / 'EXPERIMENTS.jsonl').open('a') as stream:
    stream.write(json.dumps({'schema_version':1,'experiment_id':'fixture','status':'completed','hypothesis':'synthetic fixture','change':'fixed prediction','metrics':None,'decision':'protocol only','artifacts':['prediction.csv'],'cost':None})+'\\n')
state = {'status':'running' if mode == 'wait' or (mode.startswith('fixed') and n > 1) else 'completed','candidate':candidate}
if mode.startswith('handoff-') and (n == 1 or mode == 'handoff-stuck'):
    state['status'] = 'running'
if mode == 'handoff-failed' and n > 1:
    state['status'] = 'failed'
if mode == 'fixed-invalid' and n > 1:
    state['candidate'] = {'path':'missing.csv','validation':{'fixture':True}}
if mode == 'fixed-empty' and n == 1:
    state = {'status':'running'}
temp = engine / 'native.tmp'
temp.write_text(json.dumps(state))
temp.replace(engine / 'solver-result.json')
if mode == 'handoff-exit-error':
    sys.exit(1)
if mode == 'auth':
    print(json.dumps({'type':'result','error':{'type':'authentication_error','message':'synthetic-run-key'}}),flush=True)
    sys.exit(1)
if mode == 'auth-errors':
    print(json.dumps({'type':'result','subtype':'error_during_execution','is_error':True,'errors':['API Error: 401 authentication failed synthetic-run-key']}),flush=True)
    sys.exit(1)
if mode == 'fixed-quota' and n > 1:
    print(json.dumps({'type':'result','error':{'code':'insufficient_quota'}}),flush=True)
    sys.exit(1)
if mode == 'wait' or (mode.startswith('fixed') and n > 1):
    if mode == 'fixed-tail':
        def stopped(*_):
            print(json.dumps({'type':'result','usage':{'input_tokens':99,'output_tokens':9}}),flush=True)
            sys.exit(0)
        signal.signal(signal.SIGTERM,stopped)
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    (engine / 'child.pid').write_text(str(child.pid))
    time.sleep(60)
print(json.dumps({'type':'result','usage':{'input_tokens':12,'output_tokens':3}}))
'''


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.work = self.root / 'work'
        self.work.mkdir()
        self.task = self.root / 'TASK.json'
        self.result = self.root / 'result.json'
        self.fake = self.root / 'claude'
        self.fake.write_text(FAKE)
        self.fake.chmod(0o755)
        self.payload = {
            'engine_protocol_version': 1, 'run_id': 'synthetic', 'commit_id': 'fixture',
            'strategy_version': bridge.STRATEGY, 'kaggle_url': 'synthetic-only',
            'model': {'name':'synthetic-model', 'base_url':'http://127.0.0.1:9',
                      'protocol':'anthropic-messages', 'api_key_env':'KAGGLE_AUTO_API_KEY'},
            'deadline_at': datetime.fromtimestamp(time.time() + 30, timezone.utc).isoformat(),
            'budget': {'time_limit_seconds':30, 'max_model_cost_usd':1}, 'task': {'fixture':True}}
        self.task.write_text(json.dumps(self.payload))
        self.env = dict(os.environ, KAGGLE_AUTO_TASK=str(self.task),
                        KAGGLE_AUTO_WORKSPACE=str(self.work), KAGGLE_AUTO_RESULT=str(self.result),
                        KAGGLE_AUTO_API_KEY='synthetic-run-key', KAGGLE_AUTO_RESUME='0',
                        KAGGLE_AUTO_REQUEST='/private/request.json', ANTHROPIC_AUTH_TOKEN='wrong-account')
        self.command = [sys.executable, '-I', str(BRIDGE), '--claude', str(self.fake)]
        (self.work / 'mode').write_text('complete')

    def invoke(self, resume=False):
        return subprocess.run(self.command, env=dict(self.env, KAGGLE_AUTO_RESUME=str(int(resume))),
                              capture_output=True, timeout=15).returncode

    def test_native_artifact_contract(self):
        self.assertEqual(self.invoke(), 0)
        manifest = json.loads((self.work / 'manifest.json').read_text())
        self.assertEqual(manifest['run_id'], self.payload['run_id'])
        self.assertEqual(manifest['commit_id'], self.payload['commit_id'])
        self.assertEqual(manifest['budget'], self.payload['budget'])
        self.assertEqual(manifest['deadline_at'], self.payload['deadline_at'])
        self.assertEqual(manifest['trace']['state'], 'captured')
        self.assertEqual(manifest['experiment_count'], 1)
        events = [json.loads(line) for line in (self.work / manifest['paths']['trace']).read_text().splitlines()]
        self.assertIn('native.output', {e['kind'] for e in events})
        self.assertEqual(events[-1]['kind'], 'engine.stopped')
        submission = json.loads((self.work / manifest['paths']['submission']).read_text())
        self.assertIsNone(submission['submission_id'])
        candidate = submission['candidate']
        self.assertEqual(bridge.digest(self.work / candidate['storage_path']), candidate['sha256'])
        original = (self.work / 'trace/events.jsonl').read_bytes()
        self.assertEqual(self.invoke(resume=True), 0)
        self.assertEqual((self.work / 'trace/events.jsonl').read_bytes(), original)

    def test_resource_facts_refresh_in_the_actual_cc_prompt_and_original_session(self):
        (self.work/'mode').write_text('handoff-once')
        bridge.write_json(self.work/'control/BASELINE_SUPPORT.json',{'deadline_epoch':time.time()+25,
            'tool_capabilities':['resources']})
        heartbeat=self.work/'artifacts/resources/service.json'
        bridge.write_json(heartbeat,{'status':'running','checked_epoch':time.time()})
        stop=threading.Event();seen=set()
        def host():
            while not stop.is_set():
                bridge.write_json(heartbeat,{'status':'running','checked_epoch':time.time()})
                path=self.work/'RESOURCE_REQUEST.json'
                request=json.loads(path.read_text()) if path.exists() else {}
                if request.get('id') and request['id'] not in seen:
                    seen.add(request['id']);number=len(seen)
                    bridge.write_json(self.work/'control/RESOURCE_CONTEXT.json',{'checked_epoch':time.time(),'fixture_round':number})
                    (self.work/'control/RESOURCE_CONTEXT.md').write_text('Host fixture-resource-'+str(number))
                    bridge.write_json(self.work/'RESOURCE_RESPONSE.json',{'id':request['id'],'status':'ready','request':request,'result':{}})
                stop.wait(.01)
        thread=threading.Thread(target=host);thread.start()
        try:
            self.assertEqual(self.invoke(),0)
        finally:
            stop.set();thread.join(timeout=2)
        calls=[json.loads(row) for row in self.calls()]
        self.assertIn('fixture-resource-1',calls[0][calls[0].index('-p')+1])
        self.assertIn('fixture-resource-2',calls[1][calls[1].index('-p')+1])
        self.assertNotIn('fixture-resource-1',calls[1][calls[1].index('-p')+1])
        self.assertEqual(json.loads((self.work/'.engine/resource-context-1.json').read_text())['fixture_round'],1)
        self.assertEqual(json.loads((self.work/'.engine/resource-context-2.json').read_text())['fixture_round'],2)
        session=json.loads((self.work/'.engine/checkpoint.json').read_text())['session_id']
        self.assertEqual(calls[1][calls[1].index('--resume')+1],session)

    def test_public_frontier_objective_requires_fixed_deadline_before_launch(self):
        self.payload['task']['research_objective']='exceed_public_frontier'
        self.task.write_text(json.dumps(self.payload))
        self.assertEqual(self.invoke(),1)
        self.assertFalse((self.work/'.engine/calls.jsonl').exists())

    def test_transport_interruption_resumes_same_session_without_renewing_deadline(self):
        (self.work / 'mode').write_text('transport-once')
        self.assertEqual(self.invoke(), 75)
        result = self.result_json()
        self.assertEqual(result['error'], {'code':'PROVIDER_TRANSPORT_INTERRUPTED','resumable':True})
        interrupted = json.loads((self.work / '.engine/transport-interruption.json').read_text())
        self.assertEqual(json.loads((self.work / '.engine/research-window.json').read_text())['state'],'interrupted')
        session = interrupted['session_id']
        self.assertEqual(self.invoke(resume=True), 0)
        checkpoint = json.loads((self.work / '.engine/checkpoint.json').read_text())
        self.assertEqual(checkpoint['session_id'],session)
        self.assertEqual(self.payload['deadline_at'],json.loads(self.task.read_text())['deadline_at'])
        self.assertEqual(self.result_json()['status'],'completed')
        self.assertIn('--resume',self.calls()[1])

    def test_normal_exit_with_running_candidate_gets_one_closeout_turn(self):
        (self.work / 'mode').write_text('handoff-once')
        self.assertEqual(self.invoke(), 0)
        checkpoint = json.loads((self.work / '.engine/checkpoint.json').read_text())
        calls = [json.loads(row) for row in self.calls()]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][calls[1].index('--resume') + 1], checkpoint['session_id'])
        self.assertIn('不开展新实验', calls[1][calls[1].index('-p') + 1])
        self.assertEqual(checkpoint['handoff_recovery']['research_deadline_epoch'],
                         datetime.fromisoformat(self.payload['deadline_at']).timestamp())
        self.assertEqual(self.result_json()['status'], 'completed')
        self.assertEqual(self.invoke(resume=True), 0)
        self.assertEqual(len(self.calls()), 2)

    def test_closeout_still_running_is_explicit_failure_with_candidate(self):
        (self.work / 'mode').write_text('handoff-stuck')
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(len(self.calls()), 2)
        self.assertEqual(self.result_json()['error']['code'], 'INCOMPLETE_HANDOFF')
        self.assertTrue((self.work / self.result_json()['candidate']['path']).is_file())

    def test_closeout_does_not_override_agent_failure(self):
        (self.work / 'mode').write_text('handoff-failed')
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(len(self.calls()), 2)
        self.assertEqual(self.result_json()['error']['code'], 'AGENT_REPORTED_FAILED')

    def test_nonzero_native_exit_does_not_start_closeout(self):
        (self.work / 'mode').write_text('handoff-exit-error')
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(len(self.calls()), 1)
        self.assertEqual(self.result_json()['error']['code'], 'NATIVE_ENGINE_FAILED')

    def result_json(self):
        return json.loads(self.result.read_text())

    def calls(self):
        return (self.work / '.engine/calls.jsonl').read_text().splitlines()

    def wait_for_candidate(self, process):
        deadline = time.time() + 5
        while time.time() < deadline:
            if self.result.exists() and self.result_json().get('candidate'):
                return
            if process.poll() is not None:
                self.fail('Bridge exited before publishing candidate')
            time.sleep(0.03)
        self.fail('Candidate was not published')

    def test_delivery_and_completed_resume_do_not_repeat(self):
        self.assertEqual(self.invoke(), 0)
        result = self.result_json()
        self.assertEqual(result['status'], 'completed')
        frozen = self.work / result['candidate']['path']
        original = frozen.read_bytes()
        (self.work / 'prediction.csv').write_text('changed')
        self.assertEqual(frozen.read_bytes(), original)
        self.assertEqual(self.invoke(resume=True), 0)
        self.assertEqual(len(self.calls()), 1)

    def test_usage_is_forwarded_without_key(self):
        process = subprocess.run(self.command, env=self.env, capture_output=True, timeout=8, text=True)
        self.assertEqual(process.returncode, 0)
        event = json.loads(process.stdout.strip())
        self.assertEqual(event['usage'], {'input_tokens':12, 'output_tokens':3})
        self.assertNotIn('synthetic-run-key', process.stdout)

    def test_notebook(self):
        (self.work / 'mode').write_text('notebook')
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(self.result_json()['candidate']['operation_id'], 'synthetic-debug')

    def test_external_skills_are_frozen_and_progressively_read(self):
        (self.work / 'mode').write_text('shared')
        self.assertEqual(self.invoke(), 0)
        prompt = json.loads(self.calls()[0])
        self.assertIn('rsi-kaggle-ops', str(prompt))
        self.assertNotIn('rsi-tabular-modeling', str(prompt))
        self.assertNotIn('rsi-kaggle-optimize', str(prompt))
        self.assertEqual(sorted(p.parent.name for p in (self.work/'.engine/frozen').rglob('SKILL.md')), ['rsi-agent', 'rsi-kaggle-ops'])
        self.assertNotIn('Skill rsi-', str(prompt))
        event = json.loads((self.work / '.engine/skill-events.jsonl').read_text())
        self.assertEqual(event['skill'], 'rsi-kaggle-ops')
        self.assertEqual(event['scope'], 'agent')
        shared = self.work / '.engine/frozen/library/rsi-kaggle-ops/SKILL.md'
        shared.write_text('changed shared method')
        self.assertEqual(self.invoke(resume=True), 1)
        self.assertEqual(len(self.calls()), 1)

    def test_config_source_is_frozen_and_missing_source_does_not_break_resume(self):
        import shutil
        source = self.root / 'custom-library'
        original = bridge.load_config(bridge.DEFAULT_SKILLS_CONFIG)['library_path']
        shutil.copytree(original, source, ignore=shutil.ignore_patterns('.git', '__pycache__', '*.egg-info'))
        config = self.root / 'skills.json'
        config.write_text(json.dumps({'library_path': './custom-library', 'selection': 'auto'}))
        self.command += ['--skills-config', str(config)]
        self.assertEqual(self.invoke(), 0)
        shutil.rmtree(source)
        self.assertEqual(self.invoke(resume=True), 0)
        config.write_text(json.dumps({'library_path': './different', 'selection': 'auto'}))
        self.assertEqual(self.invoke(resume=True), 1)
        self.assertEqual(len(self.calls()), 1)

    def test_config_generator_uses_absolute_paths(self):
        config = self.root / 'engine.json'
        self.assertEqual(subprocess.run([sys.executable, str(BRIDGE), '--write-engine-config', str(config)],
                                        capture_output=True, timeout=5, cwd=self.root).returncode, 0)
        value = json.loads(config.read_text())
        self.assertTrue(Path(value['command'][0]).is_absolute())
        self.assertEqual(Path(value['command'][2]), BRIDGE.resolve())
        self.assertIn('--framework-fingerprint', value['command'])

    def test_changed_main_agent_identity_never_launches(self):
        from rsi_skills import catalog, fingerprint
        shared = fingerprint(catalog())
        wrong = '0' * 64
        self.payload['strategy_version'] = bridge.strategy_version(shared, wrong)
        self.task.write_text(json.dumps(self.payload))
        self.command += ['--skills-fingerprint', shared, '--framework-fingerprint', wrong]
        self.assertEqual(self.invoke(), 1)
        self.assertFalse((self.work / '.engine/calls.jsonl').exists())

    def test_live_original_native_job_blocks_resume(self):
        self.assertEqual(self.invoke(), 0)
        checkpoint_path = self.work / '.engine/checkpoint.json'
        checkpoint = json.loads(checkpoint_path.read_text())
        sleeper = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        try:
            checkpoint.update(native_pid=sleeper.pid, native_identity=bridge.process_identity(sleeper.pid))
            checkpoint_path.write_text(json.dumps(checkpoint))
            result = self.result_json()
            result['status'] = 'running'
            self.result.write_text(json.dumps(result))
            self.assertEqual(self.invoke(resume=True), 1)
            self.assertEqual(len(self.calls()), 1)
        finally:
            sleeper.terminate()
            sleeper.wait()

    def test_expired_does_not_launch(self):
        self.payload['deadline_at'] = '2000-01-01T00:00:00Z'
        self.task.write_text(json.dumps(self.payload))
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.result_json()['error']['code'], 'DEADLINE_REACHED')
        self.assertFalse((self.work / '.engine/calls.jsonl').exists())

    def test_missing_checkpoint_does_not_restart(self):
        self.assertEqual(self.invoke(resume=True), 1)
        self.assertFalse((self.work / '.engine/calls.jsonl').exists())

    def test_changed_task_and_frozen_method_rejected(self):
        self.assertEqual(self.invoke(), 0)
        self.payload['budget']['max_model_cost_usd'] = 2
        self.task.write_text(json.dumps(self.payload))
        self.assertEqual(self.invoke(resume=True), 1)
        self.assertEqual(len(self.calls()), 1)

    def test_frozen_method_change_rejected(self):
        self.assertEqual(self.invoke(), 0)
        (self.work / '.engine/frozen/memory/INDEX.md').write_text('changed')
        self.assertEqual(self.invoke(resume=True), 1)
        self.assertEqual(len(self.calls()), 1)

    def test_ordinary_429_is_failed_and_errors_do_not_leak_key(self):
        (self.work / 'mode').write_text('fail429')
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.result_json()['status'], 'failed')
        self.assertNotIn('synthetic-run-key', self.result.read_text())
        self.assertNotIn('synthetic-run-key', (self.work / '.engine/claude.jsonl').read_text())

    def test_structured_quota_is_exhausted(self):
        (self.work / 'mode').write_text('quota')
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(self.result_json()['status'], 'budget_exhausted')

    def test_stop_and_resume_original_session(self):
        (self.work / 'mode').write_text('wait')
        process = subprocess.Popen(self.command, env=self.env)
        self.addCleanup(lambda: process.kill() if process.poll() is None else None)
        self.wait_for_candidate(process)
        # Concurrent invocation cannot clobber the live result.
        before = self.result.read_bytes()
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(before, self.result.read_bytes())
        process.send_signal(signal.SIGTERM)
        self.assertEqual(process.wait(timeout=5), 130)
        child_pid = int((self.work / '.engine/child.pid').read_text())
        self.assertIsNone(bridge.process_identity(child_pid))
        checkpoint = json.loads((self.work / '.engine/checkpoint.json').read_text())
        (self.work / 'mode').write_text('complete')
        self.assertEqual(self.invoke(resume=True), 0)
        args = json.loads(self.calls()[-1])
        self.assertEqual(args[args.index('--resume') + 1], checkpoint['session_id'])
        self.assertEqual(len(self.calls()), 2)

    def test_deadline_stops_native_and_preserves_candidate(self):
        self.payload['deadline_at'] = datetime.fromtimestamp(time.time() + 1.5, timezone.utc).isoformat()
        self.task.write_text(json.dumps(self.payload))
        (self.work / 'mode').write_text('wait')
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.result_json()['error']['code'], 'DEADLINE_REACHED')
        self.assertTrue((self.work / self.result_json()['candidate']['path']).is_file())

    def fixed_window(self, mode='fixed'):
        self.payload['strategy_version'] = bridge.strategy_version(stop_policy='fixed-deadline', delivery_reserve_seconds=.5)
        self.payload['deadline_at'] = datetime.fromtimestamp(time.time() + 3.6, timezone.utc).isoformat()
        self.task.write_text(json.dumps(self.payload))
        self.command += ['--research-stop-policy', 'fixed-deadline', '--delivery-reserve-seconds', '.5']
        (self.work / 'mode').write_text(mode)

    def test_fixed_window_continues_original_session_and_returns_latest_candidate(self):
        self.fixed_window();original = self.payload['deadline_at'];start = time.time()
        self.assertEqual(self.invoke(), 0)
        self.assertGreater(time.time()-start, 1.4)
        self.assertEqual(len(self.calls()), 2)
        first, second = map(json.loads,self.calls())
        self.assertEqual(first[first.index('--session-id')+1],second[second.index('--resume')+1])
        value = self.result_json();self.assertEqual(value['status'],'completed')
        self.assertEqual((self.work/value['candidate']['path']).read_text(),'id,target\n0,2\n')
        window = json.loads((self.work/'.engine/research-window.json').read_text())
        self.assertTrue(window['research_window_completed']);self.assertEqual(window['native_invocations'],2)
        self.assertEqual(json.loads((self.work/'.engine/task.json').read_text())['deadline_at'],original)

    def test_fixed_window_retains_last_valid_candidate_if_successor_is_missing(self):
        self.fixed_window('fixed-invalid');self.assertEqual(self.invoke(),0)
        value=self.result_json();self.assertEqual(value['status'],'completed')
        self.assertEqual((self.work/value['candidate']['path']).read_text(),'id,target\n0,1\n')

    def test_fixed_cutoff_forwards_usage_written_during_native_shutdown(self):
        self.fixed_window('fixed-tail')
        result=subprocess.run(self.command,env=self.env,capture_output=True,text=True,timeout=15)
        self.assertEqual(result.returncode,0)
        events=[json.loads(line) for line in result.stdout.splitlines()]
        self.assertIn({'input_tokens':99,'output_tokens':9},[event.get('usage') for event in events])
        self.assertIn('"input_tokens": 99',(self.work/'.engine/claude.jsonl').read_text())

    def test_normal_turn_without_a_candidate_does_not_end_fixed_research(self):
        self.fixed_window('fixed-empty');self.assertEqual(self.invoke(),0)
        self.assertEqual(len(self.calls()),2);self.assertEqual(self.result_json()['status'],'completed')

    def test_auth_failure_retains_candidate_and_marks_research_interrupted(self):
        self.fixed_window('auth');self.assertEqual(self.invoke(),1)
        value=self.result_json();self.assertEqual(value['error']['code'],'AUTHENTICATION_FAILED')
        self.assertTrue((self.work/value['candidate']['path']).is_file());self.assertEqual(len(self.calls()),1)
        window=json.loads((self.work/'.engine/research-window.json').read_text())
        self.assertEqual(window['state'],'interrupted');self.assertFalse(window['research_window_completed'])
        self.assertNotIn('synthetic-run-key',json.dumps(value))

    def test_native_error_list_is_classified_as_auth_without_retries(self):
        self.fixed_window('auth-errors');self.assertEqual(self.invoke(),1)
        self.assertEqual(self.result_json()['error']['code'],'AUTHENTICATION_FAILED')
        self.assertEqual(len(self.calls()),1)
        self.assertTrue((self.work/self.result_json()['candidate']['path']).is_file())

    def test_quota_ends_fixed_research_without_replacing_valid_checkpoint(self):
        self.fixed_window('fixed-quota');self.assertEqual(self.invoke(),0)
        self.assertEqual(self.result_json()['status'],'budget_exhausted');self.assertEqual(len(self.calls()),2)
        self.assertTrue((self.work/self.result_json()['candidate']['path']).is_file())
        window=json.loads((self.work/'.engine/research-window.json').read_text())
        self.assertFalse(window['research_window_completed']);self.assertEqual(window['reason'],'PROVIDER_QUOTA_EXHAUSTED')

    def test_fixed_descriptor_freezes_the_stop_policy_and_delivery_reserve(self):
        p=self.root/'fixed-engine.json'
        result=subprocess.run([sys.executable,str(BRIDGE),'--write-engine-config',str(p),'--research-stop-policy','fixed-deadline','--delivery-reserve-seconds','3600'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        command=json.loads(p.read_text())['command']
        self.assertEqual(command[command.index('--research-stop-policy')+1],'fixed-deadline')
        self.assertEqual(float(command[command.index('--delivery-reserve-seconds')+1]),3600)
        self.assertIn('fixed-deadline',json.loads(p.read_text())['strategy_version'])

    def test_fixed_descriptor_without_delivery_time_is_rejected(self):
        p=self.root/'invalid-fixed.json'
        result=subprocess.run([sys.executable,str(BRIDGE),'--write-engine-config',str(p),'--research-stop-policy','fixed-deadline'],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertFalse(p.exists())

    def test_resume_after_research_cutoff_keeps_versions_without_new_model_calls(self):
        self.fixed_window('wait');self.assertEqual(self.invoke(),0)
        before=json.loads((self.work/'manifest.json').read_text())['versions']
        result=self.result_json();result['status']='running';self.result.write_text(json.dumps(result))
        self.assertEqual(self.invoke(True),0);self.assertEqual(len(self.calls()),1)
        self.assertEqual(json.loads((self.work/'manifest.json').read_text())['versions'],before)
        window=json.loads((self.work/'.engine/research-window.json').read_text())
        self.assertFalse(window['research_window_completed']);self.assertEqual(window['state'],'interrupted')

    def test_auth_interruption_is_not_converted_to_completion_on_late_resume(self):
        self.fixed_window('auth');self.assertEqual(self.invoke(),1)
        cutoff=datetime.fromisoformat(self.payload['deadline_at']).timestamp()-.5
        time.sleep(max(0,cutoff-time.time())+.05)
        self.assertEqual(self.invoke(True),1);self.assertEqual(len(self.calls()),1)
        self.assertEqual(self.result_json()['error']['code'],'AUTHENTICATION_FAILED')
        window=json.loads((self.work/'.engine/research-window.json').read_text())
        self.assertFalse(window['research_window_completed']);self.assertEqual(window['state'],'interrupted')

    def test_cutoff_resume_does_not_mark_a_still_running_original_native_as_completed(self):
        self.fixed_window('wait');self.assertEqual(self.invoke(),0)
        sleeper=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])
        try:
            path=self.work/'.engine/checkpoint.json';checkpoint=json.loads(path.read_text())
            checkpoint.update(native_pid=sleeper.pid,native_identity=bridge.process_identity(sleeper.pid));path.write_text(json.dumps(checkpoint))
            result=self.result_json();result['status']='running';self.result.write_text(json.dumps(result))
            self.assertEqual(self.invoke(True),1);self.assertEqual(len(self.calls()),1)
        finally:
            sleeper.terminate();sleeper.wait()

    def test_invalid_inputs_do_not_launch(self):
        for field, value in [('engine_protocol_version', True), ('strategy_version', 'other')]:
            with self.subTest(field=field):
                payload = dict(self.payload, **{field:value})
                self.task.write_text(json.dumps(payload))
                self.assertEqual(self.invoke(), 1)
                self.assertFalse((self.work / '.engine/calls.jsonl').exists())

    def test_candidate_cannot_escape_via_path_or_symlink(self):
        outside = self.root / 'outside.csv'
        outside.write_text('private')
        (self.work / 'escape').symlink_to(outside)
        for path in ['../outside.csv', str(outside), 'escape']:
            with self.subTest(path=path), self.assertRaises(ValueError):
                bridge.checked_candidate({'path':path, 'validation':{'fixture':True}}, self.work)


    def test_explicit_memory_view_is_supported_by_the_main_cc_entry(self):
        memory=self.root/'memory';memory.mkdir();(memory/'INDEX.md').write_text('# Synthetic M\n[C01](C01.md)');(memory/'C01.md').write_text('Synthetic conditional evidence only.')
        self.payload['task']['research_memory']={'path':str(memory),'version':'m-synthetic'}
        descriptor=self.root/'engine.json'
        subprocess.run([sys.executable,str(BRIDGE),'--write-engine-config',str(descriptor),'--claude',str(self.fake)],check=True)
        config=json.loads(descriptor.read_text());self.payload['strategy_version']=config['strategy_version'];self.task.write_text(json.dumps(self.payload));self.command=config['command']
        self.assertEqual(self.invoke(),0)
        cp=json.loads((self.work/'.engine/checkpoint.json').read_text());self.assertEqual(cp['versions']['M'],'m-synthetic');self.assertIn('memory/C01.md',cp['files'])
        self.assertEqual(self.invoke(True),0);self.assertEqual(len(self.calls()),1)

    def test_main_cc_connects_registered_mcp_tools(self):
        self.payload['task']['mcp_servers']=[{'serverName':'research','transport':'stdio','command':'/synthetic/python','args':['server.py'],'cwd':str(self.work)}]
        self.task.write_text(json.dumps(self.payload));(self.work/'mode').write_text('mcp-ok')
        self.assertEqual(self.invoke(),0)
        self.assertEqual(self.result_json()['status'],'completed')

    def test_missing_required_mcp_cannot_silently_continue_research(self):
        self.payload['task']['mcp_servers']=[{'serverName':'research','transport':'stdio','command':'/synthetic/python','args':['server.py']}]
        self.task.write_text(json.dumps(self.payload));(self.work/'mode').write_text('mcp-failed')
        self.assertEqual(self.invoke(),1)
        self.assertEqual(self.result_json()['error']['code'],'MCP_UNAVAILABLE')

if __name__ == '__main__':
    unittest.main()
