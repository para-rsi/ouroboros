import unittest
from unittest.mock import patch

from rsi_agent.director_native import run


class ResourceAffinityTests(unittest.TestCase):
    def test_explicit_shared_affinity_survives_the_main_to_host_boundary(self):
        spec = {'backend': 'native', 'role': 'executor', 'workspace': '/fixture/work',
            'evidence': '/fixture/log', 'prompt': 'CPU probe', 'session': 'fixture',
            'deadline_epoch': 100, 'native': {'host_source': '/fixture/host', 'cpu_slot': None},
            'model': 'fixture', 'output': '/fixture/work/result.json', 'max_output_tokens': 32,
            'readonly': [], 'gateway_port': 1234, 'owner': 'e1', 'cpu_slot': 1}
        with patch('rsi_agent.director_native.host_api') as api:
            api.return_value.run_request.return_value = 0
            run(spec)
            self.assertIsNone(api.return_value.run_request.call_args.args[0]['native']['cpu_slot'])
            del spec['native']['cpu_slot']
            run(spec)
            self.assertEqual(api.return_value.run_request.call_args.args[0]['native']['cpu_slot'], 1)


if __name__ == '__main__':
    unittest.main()
