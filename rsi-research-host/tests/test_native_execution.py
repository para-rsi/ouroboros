"""Shared Host request lifecycle; no paid models, GPU or public requests."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from rsi_ml.native_execution import build_cli, read, save, support_services, terminate_tree


def running(pid):
    try:
        return Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()[0] not in ('Z', 'X')
    except FileNotFoundError:
        return False


class NativeExecutionTests(unittest.TestCase):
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


if __name__ == '__main__':unittest.main()
