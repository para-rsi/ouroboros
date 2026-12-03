"""Shared Host request lifecycle; no paid models, GPU or public requests."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from rsi_ml.native_execution import build_cli, build_codex_cli, decode_native_object, read, run_request, save, source_revision, support_services, terminate_tree
from unittest.mock import patch


def running(pid):
    try:
        return Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()[0] not in ('Z', 'X')
    except FileNotFoundError:
        return False


class NativeExecutionTests(unittest.TestCase):
    def test_claude_terminal_result_preserves_native_error_in_exit_receipt(self):
        if not all(shutil.which(name) for name in ('unshare', 'mount', 'ip')):
            self.skipTest('Native namespace tools unavailable')
        if subprocess.run(['unshare', '--user', '--map-root-user', 'true'], capture_output=True).returncode:
            self.skipTest('Native user namespaces unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            binary = base/'bin/claude-fixture'
            binary.parent.mkdir()
            binary.write_text("#!/usr/bin/python3\nimport json\nfrom pathlib import Path\n"
                              "event=json.loads(Path('event.json').read_text())\n"
                              "print(json.dumps(event))\nraise SystemExit(int(event['is_error']))\n")
            binary.chmod(0o700)
            for name, failed, status in [('reset', True, None), ('auth', True, 401), ('successful', False, None)]:
                with self.subTest(name=name):
                    work = base/name
                    evidence = base/(name+'-evidence')
                    work.mkdir()
                    message = 'API Error: Connection dropped (ECONNRESET)'
                    save(work/'event.json', {'type':'result', 'subtype':'success', 'is_error':failed,
                                             'result':message, 'api_error_status':status})
                    request = {'schema_version':1, 'workspace':str(work), 'evidence':str(evidence),
                               'session':name, 'deadline_epoch':time.time()+20, 'prompt':'fixture',
                               'model_gateway':{'port':9,'owner':name},
                               'native':{'claude':str(binary),'python':sys.executable,'threads':1,'memory_gib':2},
                               'cli':{'model':'fixture'}}
                    self.assertEqual(run_request(request), int(failed))
                    expected = {'message':message} if failed else None
                    if status is not None:
                        expected['status'] = status
                    self.assertEqual(read(evidence/'EXIT.json')['native_error'], expected)
                    self.assertEqual(read(evidence/'RESULT.json')['result_event']['is_error'], failed)

    def test_export_does_not_inherit_ancestor_repository_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def git(*args):
                return subprocess.check_output(['git','-C',str(root),*args],stderr=subprocess.DEVNULL,text=True).strip()
            git('init')
            package=root/'research-host';package.mkdir()
            (package/'pyproject.toml').write_text('[project]\nname="host"\n')
            git('add','research-host/pyproject.toml')
            git('-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-m','one')
            self.assertEqual(source_revision(package),git('rev-parse','HEAD'))
            export=root/'ignored/source/host/research-host';export.mkdir(parents=True)
            (export/'pyproject.toml').write_text('[project]\nname="copy"\n')
            self.assertIsNone(source_revision(export))
            (package/'pyproject.toml').write_text('[project]\nname="host2"\n')
            git('add','research-host/pyproject.toml')
            git('-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-m','two')
            self.assertIsNone(source_revision(export))
            from rsi_ml import preflight
            with patch.object(preflight,'ROOT',export):
                exported=preflight.source_version()
            self.assertIsNone(exported['host_commit'])
            self.assertIsNone(exported['host_changes'])

    def test_real_revision_mismatch_records_exit_before_any_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);work=root/'work';work.mkdir()
            request={'schema_version':1,'workspace':str(work),'evidence':str(root/'evidence'),
                'deadline_epoch':time.time()+30,'session':'mismatch','expected_host_commit':'different-revision',
                'model_gateway':{'base_url':'http://unused.invalid'},'native':{},'cli':{}}
            runtime=Path(__file__).resolve().parents[1]/'control/housing-v3-ds41-20261023'
            sys.path.insert(0,str(runtime))
            with patch('ds41_runtime.run_turn') as payload:
                with self.assertRaisesRegex(ValueError,'Host revision differs'):
                    run_request(request)
            payload.assert_not_called()
            exit=read(root/'evidence/EXIT.json')
            self.assertEqual(exit['exit_code'],1)
            self.assertEqual(exit['failure'],'ValueError')
            self.assertIn('Host revision differs',exit['detail'])

    def test_complete_fenced_json_is_accepted_without_guessing_or_repairing_fields(self):
        expected={'id':'director-r2','action':'dispatch','tasks':[{'id':'t104'}]}
        for text in [json.dumps(expected),'```json\n'+json.dumps(expected)+'\n```']:
            self.assertEqual(decode_native_object(text),expected)
        for text in ['[]','Explanation\n'+json.dumps(expected),'```json\n{"incomplete":']:
            with self.assertRaises(ValueError):decode_native_object(text)

    def test_fresh_declared_output_survives_unstructured_final_but_stale_file_does_not(self):
        runtime=Path(__file__).resolve().parents[1]/'control/housing-v3-ds41-20261023'
        sys.path.insert(0,str(runtime))
        for fresh in (True,False):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);work=root/'work';work.mkdir();out=work/'DECISION.json'
                expected={'id':'decision','action':'wait','based_on_revision':8}
                if not fresh:save(out,expected);os.utime(out,(1,1))
                def finished(*args,**kwargs):
                    if fresh:save(out,expected)
                    return {'exit_code':0,'completed':False,'failure':'CODEX_STRUCTURED_OUTPUT_MISSING',
                            'result_event':{'is_error':False},'response_models':[]}
                request={'schema_version':1,'workspace':str(work),'evidence':str(root/'evidence'),
                         'prompt':'fixture','session':'fixture','deadline_epoch':time.time()+20,
                         'native':{'executor':'codex'},'model_gateway':{'port':9,'owner':'fixture'},
                         'cli':{'output_path':str(out)}}
                with patch('ds41_runtime.run_turn',side_effect=finished):code=run_request(request)
                self.assertEqual(code,0 if fresh else 1)
                self.assertEqual((root/'evidence/DECLARED_OUTPUT_RECOVERY.json').exists(),fresh)

    def test_mcp_required_config_and_cli_permissions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'mcp.json'
            save(path, {'mcpServers': {'research': {'type': 'stdio', 'command': '/fixture'}}})
            request = {'native': {'claude': '/fixture'}, 'cli': {'model': 'fixture', 'tools': 'Read,Bash'},
                       'mcp': {'config_path': str(path), 'required_servers': ['research']},
                       'session': 'fixture', 'prompt': 'fixture', 'readonly': ['/fixture/input']}
            argv = build_cli(request, Path(folder) / 'settings.json')
            self.assertIn('Read,Bash,mcp__research__*', argv)
            self.assertIn('--add-dir', argv)
            request['mcp']['required_servers'] = ['missing']
            with self.assertRaises(ValueError):
                build_cli(request, '/fixture/settings')

    def test_claude_turn_limit_supports_explicit_deadline_only(self):
        request = {'native': {'claude': '/fixture'}, 'cli': {'model': 'fixture'},
                   'session': 'fixture', 'prompt': 'fixture'}
        argv = build_cli(request, '/fixture/settings')
        self.assertEqual(argv[argv.index('--max-turns') + 1], '48')
        request['cli']['max_turns'] = None
        self.assertNotIn('--max-turns', build_cli(request, '/fixture/settings'))
        request['cli']['max_turns'] = 12
        argv = build_cli(request, '/fixture/settings')
        self.assertEqual(argv[argv.index('--max-turns') + 1], '12')

    def test_long_claude_prompt_stays_out_of_exec_arguments_on_start_and_resume(self):
        prompt = '研究记录' * 16000
        request = {'native': {'claude': '/fixture'}, 'cli': {'model': 'fixture'},
                   'session': 'fixture-session', 'prompt': prompt}
        for resume in (False, True):
            request['resume'] = resume
            argv = build_cli(request, '/fixture/settings')
            self.assertNotIn(prompt, argv)
            self.assertIn('-p', argv)
            session_flag = '--resume' if resume else '--session-id'
            self.assertEqual(argv[argv.index(session_flag) + 1], 'fixture-session')

    def test_host_only_credential_mapping_and_reused_service_ownership(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work, evidence = root / 'work', root / 'evidence'
            work.mkdir(); evidence.mkdir()
            credential = root / 'private.env'
            credential.write_text('DEPLOYED_NAME="test-value-only"\n')
            heartbeat = root / 'service.json'
            external_heartbeat = root / 'external.json'
            save(external_heartbeat, {'status': 'running', 'checked_epoch': time.time()})
            external = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(30)'])
            before = os.environ.get('CANONICAL_TEST_KEY')
            code = "import json,os,time;from pathlib import Path;Path(" + repr(str(heartbeat)) + ").write_text(json.dumps({'status':'running','checked_epoch':time.time(),'secret_mapped':os.environ.get('CANONICAL_TEST_KEY')=='test-value-only'}));time.sleep(30)"
            request = {'workspace': str(work), 'evidence': str(evidence), 'deadline_epoch': time.time()+15,
                       'services': [{'name': 'external', 'command': ['/not-started'], 'heartbeat': str(external_heartbeat)},
                         {'name': 'owned', 'command': [sys.executable, '-c', code], 'heartbeat': str(heartbeat),
                          'credential_bindings': {'CANONICAL_TEST_KEY': {'file': str(credential), 'variable': 'DEPLOYED_NAME'}}}]}
            try:
                with support_services(request):
                    self.assertTrue(read(heartbeat)['secret_mapped'])
                    services = read(evidence / 'SERVICES.json')
                    self.assertFalse(services[0]['owned'])
                    owned_pid = services[1]['pid']
                self.assertFalse(running(owned_pid))
                self.assertIsNone(external.poll())
                self.assertTrue(os.environ.get('CANONICAL_TEST_KEY') == before)
                self.assertEqual(credential.read_text(), 'DEPLOYED_NAME="test-value-only"\n')
            finally:
                external.terminate(); external.wait()

    def test_tree_termination_includes_children_in_other_sessions_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'child.json'
            script = "import json,subprocess,sys,time;from pathlib import Path;p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True);Path(" + repr(str(path)) + ").write_text(json.dumps({'pid':p.pid}));time.sleep(30)"
            owned = subprocess.Popen([sys.executable, '-c', script], start_new_session=True)
            other = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(30)'])
            try:
                until = time.time()+5
                while not path.exists() and time.time()<until:time.sleep(.02)
                child = read(path)['pid']
                terminate_tree(owned.pid)
                owned.wait(timeout=3)
                self.assertFalse(running(child))
                self.assertIsNone(other.poll())
            finally:
                if owned.poll() is None:terminate_tree(owned.pid);owned.wait(timeout=3)
                other.terminate();other.wait()

    def test_codex_web_search_policy_chatgpt_live_overrides_and_isolation(self):
        def make_req(root, auth_mode=None, cli_extra=None, native_extra=None, req_extra=None):
            work, ev = root / 'work', root / 'ev'
            work.mkdir(parents=True, exist_ok=True); (work / 'control').mkdir(exist_ok=True); ev.mkdir(parents=True, exist_ok=True)
            codex_bin = root / 'codex'
            codex_bin.write_text('#!/bin/sh\nexit 0\n'); codex_bin.chmod(0o755)
            cli = {'model': 'gpt-6.2-sol', 'json_schema': {'type': 'object'}, **(cli_extra or {})}
            if auth_mode is not None:
                cli['auth_mode'] = auth_mode
            native = {'executor': 'codex', 'codex': str(codex_bin), **(native_extra or {})}
            return {'workspace': str(work), 'evidence': str(ev), 'session': 'ws-test',
                    'deadline_epoch': time.time() + 60, 'native': native, 'cli': cli, **(req_extra or {})}

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1. chatgpt defaults to web_search="live"
            with patch.dict(os.environ, {'RSI_CODEX_WEB_SEARCH': ''}):
                req = make_req(base / 't1', auth_mode='chatgpt')
                build_codex_cli(req)
                self.assertIn('web_search = "live"', (Path(req['workspace']) / '.agent-home/config.toml').read_text())
                self.assertEqual(read(Path(req['evidence']) / 'CODEX_CLI.json')['web_search'], 'live')

            # 2. explicit spec web_search="disabled" / "cached" overrides env
            with patch.dict(os.environ, {'RSI_CODEX_WEB_SEARCH': 'live'}):
                req = make_req(base / 't2', auth_mode='chatgpt', cli_extra={'web_search': 'disabled'})
                build_codex_cli(req)
                self.assertIn('web_search = "disabled"', (Path(req['workspace']) / '.agent-home/config.toml').read_text())
            with patch.dict(os.environ, {'RSI_CODEX_WEB_SEARCH': 'disabled'}):
                req = make_req(base / 't3', auth_mode='chatgpt', cli_extra={'web_search': 'cached'})
                build_codex_cli(req)
                self.assertIn('web_search = "cached"', (Path(req['workspace']) / '.agent-home/config.toml').read_text())

            # 3. RSI_CODEX_WEB_SEARCH=disabled disables web_search in chatgpt mode
            with patch.dict(os.environ, {'RSI_CODEX_WEB_SEARCH': 'disabled'}):
                req = make_req(base / 't4', auth_mode='chatgpt')
                build_codex_cli(req)
                self.assertIn('web_search = "disabled"', (Path(req['workspace']) / '.agent-home/config.toml').read_text())

            # 4. offline / network-disabled mode across all layers forces disabled even in chatgpt mode
            with patch.dict(os.environ, {'RSI_CODEX_WEB_SEARCH': 'live'}):
                for idx, kwargs in enumerate([
                    {'native_extra': {'network': 'none'}},
                    {'native_extra': {'network': 'isolated'}},
                    {'cli_extra': {'network': 'off', 'web_search': 'live'}},
                    {'req_extra': {'network': 'disabled', 'web_search': 'live'}},
                    {'req_extra': {'offline': True}},
                    {'native_extra': {'network_disabled': True}},
                    {'cli_extra': {'network_disabled': True, 'web_search': 'live'}},
                ]):
                    req = make_req(base / f't5_{idx}', auth_mode='chatgpt', **kwargs)
                    build_codex_cli(req)
                    self.assertIn('web_search = "disabled"', (Path(req['workspace']) / '.agent-home/config.toml').read_text())
                    self.assertEqual(read(Path(req['evidence']) / 'CODEX_CLI.json')['web_search'], 'disabled')

            # 4b. Real frozen MLE-bench & isolated U request shape (native.public_hosts=[]) MUST force disabled
            with patch.dict(os.environ, {'RSI_CODEX_WEB_SEARCH': 'live'}):
                mle_req = make_req(
                    base / 't_mle',
                    auth_mode='chatgpt',
                    native_extra={'codex_auth_mode': 'chatgpt', 'public_hosts': [], 'readonly_paths': []},
                    cli_extra={'web_search': 'live'},
                )
                build_codex_cli(mle_req)
                self.assertIn('web_search = "disabled"', (Path(mle_req['workspace']) / '.agent-home/config.toml').read_text())
                self.assertEqual(read(Path(mle_req['evidence']) / 'CODEX_CLI.json')['web_search'], 'disabled')

                u_req = make_req(
                    base / 't_u',
                    auth_mode='chatgpt',
                    native_extra={'public_hosts': []},
                )
                build_codex_cli(u_req)
                self.assertIn('web_search = "disabled"', (Path(u_req['workspace']) / '.agent-home/config.toml').read_text())

            # 4c. Public Kaggle research with explicit non-empty public_hosts -> live
            with patch.dict(os.environ, {'RSI_CODEX_WEB_SEARCH': ''}):
                pub_req = make_req(base / 't_pub', auth_mode='chatgpt', native_extra={'public_hosts': ['api.kaggle.com']})
                build_codex_cli(pub_req)
                self.assertIn('web_search = "live"', (Path(pub_req['workspace']) / '.agent-home/config.toml').read_text())
                self.assertEqual(read(Path(pub_req['evidence']) / 'CODEX_CLI.json')['web_search'], 'live')

            # 4d. Forwarded request-level web_search="disabled" overrides env
            with patch.dict(os.environ, {'RSI_CODEX_WEB_SEARCH': 'live'}):
                fwd_req = make_req(base / 't_fwd', auth_mode='chatgpt', req_extra={'web_search': 'disabled'})
                build_codex_cli(fwd_req)
                self.assertIn('web_search = "disabled"', (Path(fwd_req['workspace']) / '.agent-home/config.toml').read_text())

            # 5. non-chatgpt (gateway) ALWAYS stays disabled even if env or cli asks for live
            with patch.dict(os.environ, {'RSI_CODEX_WEB_SEARCH': 'live'}):
                req = make_req(base / 't6', auth_mode='gateway', cli_extra={'web_search': 'live'})
                build_codex_cli(req)
                self.assertIn('web_search = "disabled"', (Path(req['workspace']) / '.agent-home/config.toml').read_text())

            # 6. invalid web_search values (including False, 0, empty string, unknown string) rejected strictly
            for idx, bad_val in enumerate(('bogus', '', False, 0)):
                with self.subTest(bad_val=bad_val):
                    with patch.dict(os.environ, {'RSI_CODEX_WEB_SEARCH': 'live'}):
                        with self.assertRaises(ValueError):
                            build_codex_cli(make_req(base / f't7_{idx}', auth_mode='chatgpt', cli_extra={'web_search': bad_val}))

    def test_isolated_u_namespace_readonly_git_writable_control_and_strict_mounts(self):
        if not all(shutil.which(name) for name in ('unshare', 'mount', 'ip')):
            self.skipTest('Native namespace tools unavailable')
        if subprocess.run(['unshare', '--user', '--map-root-user', 'true'], capture_output=True).returncode:
            self.skipTest('Native user namespaces unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work = base / 'cand_host'
            (work / 'control' / 'kaggle19-baseline-20261024').mkdir(parents=True)
            sched_py = work / 'control' / 'kaggle19-baseline-20261024' / 'gpu_sched.py'
            sched_py.write_text('VALUE = 1\n')
            subprocess.run(['git', '-C', str(work), 'init', '-b', 'usys/test'], check=True, capture_output=True)
            subprocess.run(['git', '-C', str(work), 'add', '-A'], check=True, capture_output=True)
            subprocess.run(
                ['git', '-C', str(work), '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-m', 'init'],
                check=True, capture_output=True,
            )
            secret_dir = base / 'unapproved_secret'
            secret_dir.mkdir()
            (secret_dir / 'secret.txt').write_text('TOP_SECRET\n')
            # Plant workspace/data symlink pointing outside approved mounts (P0-4 vector)
            (work / 'data').symlink_to(secret_dir)

            binary = base / 'bin' / 'claude-probe'
            binary.parent.mkdir()
            binary.write_text(
                "#!/usr/bin/python3\n"
                "import json, subprocess\n"
                "from pathlib import Path\n"
                "res = {}\n"
                "# 1. .git must be read-only (writing hook/config fails)\n"
                "try:\n"
                "    Path('.git/hooks/pwn').write_text('#!/bin/sh\\n')\n"
                "    res['git_writable'] = True\n"
                "except OSError:\n"
                "    res['git_writable'] = False\n"
                "# 2. git status/diff must still work read-only\n"
                "st = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True)\n"
                "res['git_status_rc'] = st.returncode\n"
                "# 3. Tracked control/gpu_sched.py must be writable when allow_writable_control=True\n"
                "p_sched = Path('control/kaggle19-baseline-20261024/gpu_sched.py')\n"
                "p_sched.write_text('VALUE = 2\\n')\n"
                "res['sched_edited'] = p_sched.read_text() == 'VALUE = 2\\n'\n"
                "# 4. Runtime control/agent-settings.json must remain read-only\n"
                "try:\n"
                "    Path('control/agent-settings.json').write_text('{}')\n"
                "    res['settings_writable'] = True\n"
                "except OSError:\n"
                "    res['settings_writable'] = False\n"
                "# 5. strict_readonly_mounts must NOT auto-mount workspace/data symlink target\n"
                "res['secret_visible'] = Path('data/secret.txt').exists()\n"
                "Path('probe_out.json').write_text(json.dumps(res))\n"
                "print(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False, 'result': 'ok'}))\n"
            )
            binary.chmod(0o700)
            evidence = base / 'ev'
            request = {
                'schema_version': 1,
                'workspace': str(work),
                'evidence': str(evidence),
                'session': 'iso-u-probe',
                'deadline_epoch': time.time() + 20,
                'prompt': 'probe',
                'model_gateway': {'port': 9, 'owner': 'iso-u'},
                'native': {
                    'claude': str(binary),
                    'python': sys.executable,
                    'threads': 1,
                    'memory_gib': 2,
                    'readonly_git_metadata': True,
                    'allow_writable_control': True,
                    'strict_readonly_mounts': True,
                },
                'cli': {'model': 'fixture'},
            }
            self.assertEqual(run_request(request), 0)
            probe = json.loads((work / 'probe_out.json').read_text())
            self.assertFalse(probe['git_writable'], probe)
            self.assertEqual(probe['git_status_rc'], 0, probe)
            self.assertTrue(probe['sched_edited'], probe)
            self.assertFalse(probe['settings_writable'], probe)
            self.assertFalse(probe['secret_visible'], probe)
            self.assertEqual(sched_py.read_text(), 'VALUE = 2\n')

            # Negative check: symlink workspace refused directly in ds41_runtime under strict_readonly_mounts
            sym_ws = base / 'sym_ws'
            sym_ws.symlink_to(work)
            runtime_dir = Path(__file__).resolve().parents[1] / 'control/housing-v3-ds41-20261023'
            if str(runtime_dir) not in sys.path:
                sys.path.insert(0, str(runtime_dir))
            import ds41_runtime
            with self.assertRaises(ValueError):
                ds41_runtime.run_turn(
                    sym_ws, base / 'ev_sym_ws', 'probe', 's1', False, time.time() + 20,
                    execution={'native': {'strict_readonly_mounts': True}},
                )

            # Negative check: symlink .git refused under readonly_git_metadata
            bad_git_ws = base / 'bad_git_ws'
            bad_git_ws.mkdir()
            (bad_git_ws / '.git').symlink_to(work / '.git')
            bad_git_req = {
                **request,
                'workspace': str(bad_git_ws),
                'evidence': str(base / 'ev_bad_git'),
            }
            with self.assertRaises(ValueError):
                run_request(bad_git_req)


if __name__ == '__main__':unittest.main()
