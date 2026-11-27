"""Tests for Codex ChatGPT subscription auth_mode in Host native execution."""
import io
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

HOST_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_ROOT / 'src'))
sys.path.insert(0, str(HOST_ROOT / 'control/housing-v3-ds41-20261023'))

from rsi_ml.native_execution import build_codex_cli  # noqa: E402
import ds41_runtime  # noqa: E402


class TestCodexSubscriptionHost(unittest.TestCase):
    def _base_request(self, tmp, auth_mode=None, reasoning_effort=None):
        ws = Path(tmp) / 'ws'
        ev = Path(tmp) / 'ev'
        ws.mkdir()
        (ws / 'control').mkdir()
        ev.mkdir()
        codex_bin = Path(tmp) / 'codex'
        codex_bin.write_text('#!/bin/sh\nexit 0\n')
        codex_bin.chmod(0o755)
        cli = {
            'model': 'gpt-6.2-sol',
            'json_schema': {'type': 'object', 'properties': {'ok': {'type': 'boolean'}}},
        }
        if auth_mode is not None:
            cli['auth_mode'] = auth_mode
        if reasoning_effort is not None:
            cli['reasoning_effort'] = reasoning_effort
        return {
            'workspace': str(ws),
            'evidence': str(ev),
            'session': 'sess-1',
            'deadline_epoch': time.time() + 120,
            'native': {'executor': 'codex', 'codex': str(codex_bin)},
            'cli': cli,
        }

    def test_default_gateway_mode_preserves_rsi_task_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            req = self._base_request(tmp)
            build_codex_cli(req)
            cfg = (Path(req['workspace']) / '.agent-home/config.toml').read_text()
            self.assertIn('model_provider = "rsi-task"', cfg)
            self.assertIn('[model_providers.rsi-task]', cfg)
            self.assertIn('http://model.rsi/v1', cfg)
            meta = json.loads((Path(req['evidence']) / 'CODEX_CLI.json').read_text())
            self.assertEqual(meta['auth_mode'], 'gateway')

    def test_chatgpt_mode_uses_openai_provider_and_no_rsi_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            req = self._base_request(tmp, auth_mode='chatgpt', reasoning_effort='medium')
            build_codex_cli(req)
            cfg = (Path(req['workspace']) / '.agent-home/config.toml').read_text()
            self.assertIn('model = "gpt-6.2-sol"', cfg)
            self.assertIn('model_provider = "openai"', cfg)
            self.assertIn('model_reasoning_effort = "medium"', cfg)
            self.assertNotIn('[model_providers.rsi-task]', cfg)
            self.assertNotIn('http://model.rsi/v1', cfg)
            meta = json.loads((Path(req['evidence']) / 'CODEX_CLI.json').read_text())
            self.assertEqual(meta['auth_mode'], 'chatgpt')

    def test_invalid_auth_mode_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            req = self._base_request(tmp, auth_mode='bogus')
            with self.assertRaises(ValueError):
                build_codex_cli(req)

    def test_codex_1m_context_window_defaults_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            req = self._base_request(tmp, auth_mode='chatgpt')
            build_codex_cli(req)
            cfg = (Path(req['workspace']) / '.agent-home/config.toml').read_text()
            self.assertIn('model_context_window = 872000', cfg)
            self.assertIn('model_auto_compact_token_limit = 750000', cfg)

        with tempfile.TemporaryDirectory() as tmp:
            req = self._base_request(tmp, auth_mode='gateway')
            req['cli']['model_context_window'] = 1000000
            req['cli']['model_auto_compact_token_limit'] = 800000
            build_codex_cli(req)
            cfg = (Path(req['workspace']) / '.agent-home/config.toml').read_text()
            self.assertIn('model_context_window = 1000000', cfg)
            self.assertIn('model_auto_compact_token_limit = 800000', cfg)

        with tempfile.TemporaryDirectory() as tmp:
            req = self._base_request(tmp, auth_mode='gateway')
            req['cli']['model_context_window'] = 196608
            build_codex_cli(req)
            cfg = (Path(req['workspace']) / '.agent-home/config.toml').read_text()
            self.assertIn('model_context_window = 196608', cfg)
            self.assertIn('model_auto_compact_token_limit = 167116', cfg)

    def test_campaign_proxy_blocks_openai_by_default_and_allows_when_opted_in(self):
        class FakeRFile:
            def __init__(self, payload):
                self._payload = payload

            def peek(self, n=8192):
                return self._payload[:n]

        handler = object.__new__(ds41_runtime.CampaignProxyHandler)
        handler.rfile = FakeRFile(b'CONNECT chatgpt.com:443 HTTP/1.1\r\nHost: chatgpt.com:443\r\n\r\n')
        handler.wfile = io.BytesIO()
        handler.server = types.SimpleNamespace(allow_openai_subscription=False)
        handler.handle()
        self.assertIn(b'403 Forbidden', handler.wfile.getvalue())

        handler2 = object.__new__(ds41_runtime.CampaignProxyHandler)
        handler2.rfile = FakeRFile(b'CONNECT chatgpt.com:443 HTTP/1.1\r\nHost: chatgpt.com:443\r\n\r\n')
        handler2.wfile = io.BytesIO()
        handler2.server = types.SimpleNamespace(allow_openai_subscription=True)
        with mock.patch.object(ds41_runtime.proxy.Handler, 'handle', return_value='delegated') as sup:
            out = handler2.handle()
            self.assertEqual(out, 'delegated')
            sup.assert_called_once()


if __name__ == '__main__':
    unittest.main()
