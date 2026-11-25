"""Tests for Codex ChatGPT subscription routing, metering, and quota fallback."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

AGENT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_ROOT / 'integrations/kaggle-auto'))

from rsi_agent.director import Controller  # noqa: E402
from rsi_agent.director_budget import ModelBudget  # noqa: E402
from rsi_agent.harnesses.codex import CodexHarness  # noqa: E402
from rsi_agent.plugins.tier_routing import TierRoutingPlugin  # noqa: E402
from rsi_agent.plugins.transport_recovery import transport_retry_only  # noqa: E402


class TestCodexSubscriptionAgent(unittest.TestCase):
    def test_codex_harness_classifies_subscription_quota_only_in_chatgpt_mode(self):
        harness = CodexHarness()
        with tempfile.TemporaryDirectory() as tmp:
            ev = Path(tmp)
            # In chatgpt auth_mode, 429 / usage limit -> subscription_quota
            (ev / 'EXIT.json').write_text(json.dumps({
                'exit_code': 1,
                'executor': 'codex',
                'auth_mode': 'chatgpt',
                'native_error': {'message': 'You have hit your usage limit. Try again in 2 hours.'},
            }))
            self.assertEqual(harness.classify_interruption(ev), 'subscription_quota')

            # Same message in gateway auth_mode must NOT become subscription_quota
            (ev / 'EXIT.json').write_text(json.dumps({
                'exit_code': 1,
                'executor': 'codex',
                'auth_mode': 'gateway',
                'native_error': {'message': 'You have hit your usage limit.'},
            }))
            self.assertNotEqual(harness.classify_interruption(ev), 'subscription_quota')

            # Falls back to stderr.log when native_error absent
            (ev / 'EXIT.json').write_text(json.dumps({
                'exit_code': 1,
                'executor': 'codex',
                'auth_mode': 'chatgpt',
                'native_error': None,
            }))
            (ev / 'stderr.log').write_text('ERROR: HTTP 429 Too Many Requests: rate limit reached\n')
            self.assertEqual(harness.classify_interruption(ev), 'subscription_quota')

    def test_budget_record_external_usage_populates_cost_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                'started_epoch': time.time(),
                'backend': 'native',
                'model': {'name': 'gpt-6.2-sol', 'auth_mode': 'chatgpt'},
                'budget': {'deadline_epoch': time.time() + 3600, 'max_output_tokens': 8192},
            }
            budget = ModelBudget(root, cfg)
            rec = budget.record_external_usage(
                't001', 'gpt-6.2-sol',
                {
                    'input_tokens': 15000,
                    'cached_input_tokens': 12000,
                    'cache_write_input_tokens': 0,
                    'output_tokens': 350,
                    'reasoning_output_tokens': 120,
                },
                upstream='codex_subscription',
            )
            self.assertIsNotNone(rec)
            cost = json.loads((root / 'COST.json').read_text())
            self.assertEqual(cost['model_requests'], 1)
            self.assertEqual(cost['input_tokens'], 15000)
            self.assertEqual(cost['output_tokens'], 350)
            self.assertEqual(cost['requests'][0]['upstream'], 'codex_subscription')
            self.assertEqual(cost['requests'][0]['usage']['input_tokens_details']['cached_tokens'], 12000)
            self.assertEqual(cost['requests'][0]['usage']['output_tokens_details']['reasoning_tokens'], 120)

    def test_tier_routing_validation_and_cooldown_fallback(self):
        plugin = TierRoutingPlugin()
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / 'auth.json'
            auth_file.write_text('{"auth_mode": "chatgpt"}')
            cfg = {
                'backend': 'native',
                'native': {'executor': 'codex', 'codex_auth_file': str(auth_file)},
                'model': {
                    'name': 'gpt-6.2-sol',
                    'auth_mode': 'chatgpt',
                    'fallback_model': {'name': 'deepseek-v4.1-flash-1017'},
                    'cooldown_seconds': 600,
                },
                'director_model': {
                    'name': 'gpt-6.2-sol',
                    'auth_mode': 'chatgpt',
                    'fallback_model': {'name': 'deepseek-v4.1-flash-1017'},
                },
                'executor_tiers': {
                    'frontier': {
                        'name': 'gpt-6.2-astra',
                        'auth_mode': 'chatgpt',
                        'fallback_model': {'name': 'deepseek-v4.1-flash-1017'},
                    },
                    'standard': {'name': 'deepseek-v4.1-flash-1017'},
                },
                'budget': {'deadline_epoch': time.time() + 3600, 'max_output_tokens': 8192},
            }
            plugin.validate_config(cfg)

            # Missing auth file fails fast
            bad = json.loads(json.dumps(cfg))
            bad['native']['codex_auth_file'] = str(Path(tmp) / 'missing-auth.json')
            with self.assertRaises(ValueError):
                plugin.validate_config(bad)

            # Test cooldown resolution via Controller helper
            dummy = object.__new__(Controller)
            dummy.config = cfg
            dummy.state = {}
            dummy.plugins = mock.MagicMock()
            dummy.plugins.get.return_value = plugin
            entry = {'executor_tier': 'frontier'}

            # Before cooldown: uses chatgpt subscription
            eff_before = dummy._resolve_model_cfg('executor', entry)
            self.assertEqual(eff_before['name'], 'gpt-6.2-astra')
            self.assertEqual(eff_before['auth_mode'], 'chatgpt')

            # During cooldown: switches to fallback_model over gateway
            dummy.state['chatgpt_cooldown_until'] = time.time() + 600
            eff_during = dummy._resolve_model_cfg('executor', entry)
            self.assertEqual(eff_during['name'], 'deepseek-v4.1-flash-1017')
            self.assertEqual(eff_during['auth_mode'], 'gateway')

            # After cooldown expires: restores chatgpt subscription automatically
            dummy.state['chatgpt_cooldown_until'] = time.time() - 1
            eff_after = dummy._resolve_model_cfg('executor', entry)
            self.assertEqual(eff_after['name'], 'gpt-6.2-astra')
            self.assertEqual(eff_after['auth_mode'], 'chatgpt')

    def test_subscription_quota_is_transport_retry_only(self):
        res = {'status': 'failed', 'native_interruption': 'subscription_quota'}
        self.assertTrue(transport_retry_only(res, True))
        self.assertFalse(transport_retry_only(res, False))

    def test_handle_subscription_quota_triggers_cooldown_and_reports_fallback(self):
        plugin = TierRoutingPlugin()
        dummy = object.__new__(Controller)
        dummy.config = {
            'model': {
                'name': 'gpt-6.2-sol',
                'auth_mode': 'chatgpt',
                'fallback_model': {'name': 'deepseek-v4.1-flash-1017'},
                'cooldown_seconds': 300,
            },
            'director_model': {
                'name': 'gpt-6.2-sol',
                'auth_mode': 'chatgpt',
                'cooldown_seconds': 300,
            },
        }
        dummy.state = {}
        dummy.plugins = mock.MagicMock()
        dummy.plugins.get.return_value = plugin
        dummy.event = mock.MagicMock()
        dummy.save = mock.MagicMock()

        # Executor has fallback_model -> True + cooldown set
        self.assertTrue(dummy._handle_subscription_quota('executor', {'owner': 't001'}))
        self.assertGreater(dummy.state['chatgpt_cooldown_until'], time.time() + 200)
        # Director has no fallback_model -> False
        self.assertFalse(dummy._handle_subscription_quota('director', {'owner': 'director-0'}))


if __name__ == '__main__':
    unittest.main()
