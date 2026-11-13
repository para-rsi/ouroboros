import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi_ml.resource_scope import command, enter_partition, observe, validate


class ResourceScopeTests(unittest.TestCase):
    def spec(self):
        return {'unit': 'rsi-test', 'uid': 1001, 'gid': 1001, 'cpu_count': 2,
                'memory_gib': 4, 'cpus': [0, 1], 'wall_seconds': 60,
                'working_directory': '/fixture', 'command': ['/bin/true'],
                'inherit_environment': ['KAGGLE_AUTO_API_KEY']}

    def test_kernel_values_required_not_only_systemd_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            with self.assertRaises(RuntimeError):
                observe(self.spec(), p)
            (p / 'cpu.max').write_text('200000 100000')
            (p / 'memory.max').write_text(str(4 * 1024**3))
            (p / 'cpuset.cpus.effective').write_text('0-1')
            with patch('os.getuid', return_value=1001):
                self.assertEqual(observe(self.spec(), p)['cpuset'], [0, 1])
            (p / 'cpu.max').write_text('400000 100000')
            with self.assertRaises(RuntimeError):
                observe(self.spec(), p)

    def test_system_unit_still_runs_payload_as_ordinary_user_and_inherits_by_name(self):
        argv = command(self.spec(), '/fixture/resource.json')
        self.assertEqual(argv[:2], ['sudo', '-n'])
        self.assertIn('systemd-run', argv)
        self.assertIn('--property=User=1001', argv)
        self.assertIn('--property=MemoryMax=' + str(4 * 1024**3), argv)
        self.assertNotIn('--setenv=KAGGLE_AUTO_API_KEY', argv)
        self.assertFalse(any('KAGGLE_AUTO_API_KEY' in value for value in argv))
        self.assertNotIn('--user', argv)

    def test_fixed_shares_cannot_overlap_or_exceed_group_memory(self):
        spec = self.spec()
        spec['partitions'] = [dict(cpu_count=1, cpus=[0], memory_gib=2),
                              dict(cpu_count=1, cpus=[1], memory_gib=2)]
        self.assertIn('--property=Delegate=cpu cpuset memory', command(spec, '/fixture/request.json'))
        spec['partitions'][1]['cpus'] = [0]
        with self.assertRaises(ValueError):
            validate(spec)
        spec['partitions'][1].update(cpus=[1], memory_gib=4)
        with self.assertRaises(ValueError):
            validate(spec)

    def test_role_rejects_incorrect_actual_kernel_share(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'cgroup.procs').touch()
            (root / 'cpu.max').write_text('800000 100000')
            (root / 'cpuset.cpus.effective').write_text('8-15')
            (root / 'memory.max').write_text(str(64 * 1024**3))
            with patch.dict(os.environ, {'RSI_HOST_CPU_PARTITIONS': json.dumps({'1': folder})}):
                result = enter_partition(dict(cpu_slot=1, threads=8, memory_gib=64))
                self.assertEqual(result['cpuset'], list(range(8, 16)))
                (root / 'memory.max').write_text(str(128 * 1024**3))
                with self.assertRaises(RuntimeError):
                    enter_partition(dict(cpu_slot=1, threads=8, memory_gib=64))


if __name__ == '__main__':
    unittest.main()
