from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import URLError

from integrations.gen2_ops.heterogeneous_critic import HeterogeneousCritic


class CriticTests(unittest.TestCase):
    token = "synthetic-gateway-value-4827"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "private.json"
        self.calls = []
        self.status = 200
        self.redirect = False
        self.message = {"content": json.dumps({
            "summary": f"Check the holdout. {self.token}",
            "probes": [{"hypothesis": "Holdout could overlap", "procedure": "Compare task IDs",
                        "expected_signal": "Intersection is empty"}],
        })}
        fixture = self

        class Gateway(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                data = self.rfile.read(int(self.headers["Content-Length"]))
                fixture.calls.append((self.path, self.headers.get("Authorization"), json.loads(data)))
                self.send_response(fixture.status)
                if fixture.redirect:
                    self.send_header("Location", "/redirected")
                self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": fixture.message}]}).encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.config.write_text(json.dumps({"url": f"http://127.0.0.1:{server.server_port}/critic",
                                           "token": self.token, "family": "review", "model": "local-mock"}))
        self.config.chmod(0o600)

    def critic(self, **kwargs):
        options = {"mode": "live", "config_path": self.config, "state_dir": self.root / "state"}
        return HeterogeneousCritic(**(options | kwargs))

    def review(self, **kwargs):
        options = {"round_id": "round-3", "source_family": "research", "context": "compare the baselines",
                   "stalled_rounds": 2}
        return self.critic().review(**(options | kwargs))

    def test_host_auth_and_text_advice_via_local_gateway(self):
        with patch.dict(os.environ, {"CRITIC_API_TOKEN": "ambient-value"}, clear=False):
            result = self.review(context="Check holdout. Cookie: sid=synthetic-cookie-value")
            self.assertEqual(os.environ["CRITIC_API_TOKEN"], "ambient-value")
        self.assertEqual(self.calls[0][1], f"Bearer {self.token}")
        self.assertNotIn("synthetic-cookie-value", json.dumps(self.calls[0][2]))
        self.assertNotIn(self.token, json.dumps(result))
        self.assertEqual(result["probes"][0]["expected_signal"], "Intersection is empty")
        self.assertNotIn("tools", self.calls[0][2])

    def test_legacy_kaggle_json_key_is_redacted_in_loopback_request_body(self):
        secret = "fixture-legacy-review-value"
        context = "Found config " + json.dumps({"key": secret, "username": "fixture-account"})
        self.review(context=context)
        body = json.dumps(self.calls[0][2])
        self.assertNotIn(secret, body)
        self.assertIn("fixture-account", body)
        self.assertIn("[REDACTED]", body)

    def test_trigger_or_split_and_different_family(self):
        with self.assertRaises(PermissionError):
            self.review(stalled_rounds=1)
        with self.assertRaises(PermissionError):
            self.review(source_family=" REVIEW ")
        self.assertFalse(self.calls)
        self.review(stalled_rounds=0, direction_split=True)
        self.assertEqual(len(self.calls), 1)

    def test_offline_and_oversized_utf8_never_open_connection(self):
        for mode in ("blind", "replay"):
            with self.assertRaises(PermissionError):
                self.critic(mode=mode).review(round_id="r", source_family="research", context="fixture",
                                              stalled_rounds=4)
        with self.assertRaises(ValueError):
            self.review(context="测" * 6667)
        with self.assertRaises(ValueError):
            self.review(context="x" * 19999)
        self.assertFalse(self.calls)

    def test_concurrent_admissions_share_persistent_round_budget(self):
        def attempt(_):
            try:
                self.review()
                return True
            except PermissionError:
                return False

        with ThreadPoolExecutor(max_workers=5) as workers:
            self.assertEqual(sum(workers.map(attempt, range(5))), 2)
        self.assertEqual(len(self.calls), 2)
        with self.assertRaises(PermissionError):
            self.review()
        self.review(round_id="round-4")
        self.assertEqual(len(self.calls), 3)

    def test_failed_gateway_attempt_consumes_budget_and_hides_upstream_body(self):
        self.status = 503
        critic = self.critic(max_calls_per_round=1)
        args = {"round_id": "r", "source_family": "research", "context": "fixture", "stalled_rounds": 2}
        with self.assertRaises(RuntimeError) as exc:
            critic.review(**args)
        self.assertNotIn(self.token, str(exc.exception))
        with self.assertRaises(PermissionError):
            critic.review(**args)
        self.assertEqual(len(self.calls), 1)

    def test_proxy_connection_failure_preserves_round_budget(self):
        config = json.loads(self.config.read_text())
        config['proxy_url'] = config['url'].removesuffix('/critic')
        config['url'] = 'https://critic.example.test/v1/chat/completions'
        self.config.write_text(json.dumps(config))
        with patch('integrations.gen2_ops.heterogeneous_critic.build_opener') as opener:
            opener.return_value.open.side_effect = URLError('connection refused')
            with self.assertRaises(RuntimeError):
                self.review()
            request = opener.return_value.open.call_args.args[0]
            self.assertEqual(request._tunnel_host, 'critic.example.test')
            self.assertIn(config['proxy_url'].split('://', 1)[1], request.host)
        self.assertFalse((self.root / 'state/round-3.json').exists())
        self.config.write_text(json.dumps({**config, 'url': config['proxy_url'] + '/critic', 'proxy_url': None}))
        self.assertTrue(self.review()['probes'])

    def test_redirect_is_not_followed_with_host_credentials(self):
        self.redirect = True
        self.status = 307
        with self.assertRaises(RuntimeError):
            self.review()
        self.assertEqual([call[0] for call in self.calls], ["/critic"])

    def test_shared_gateway_config_does_not_authorize_host_forwarding(self):
        self.config.chmod(0o644)
        with self.assertRaises(PermissionError):
            self.review()
        self.assertFalse(self.calls)

    def test_tool_calls_and_unstructured_advice_rejected(self):
        self.message["tool_calls"] = [{"type": "function"}]
        with self.assertRaises(ValueError):
            self.review()
        self.message = {"content": "plain text"}
        with self.assertRaises(ValueError):
            self.review()
