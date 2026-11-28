"""Tests for dynamic hot-reloadable GPU pool policy, UUID dedup, FIFO fairness, and unified gpu16 local mounts."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'control/kaggle19-baseline-20261024/gpu_sched.py'


def load_sched(name, env=None):
    spec = importlib.util.spec_from_file_location(name, SOURCE)
    with patch.dict(os.environ, env or {}, clear=False):
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class DynamicGpuPoolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.policy_path = self.root / 'pool-policy.json'
        self.pools = {
            'gpu52': {'host': 'fixture52', 'base': '/shared/rt', 'local_base': str(self.root / 'rt'), 'shared_workspace': True, 'indices': []},
            'gpu03': {'host': 'fixture03', 'base': '/shared/rt', 'local_base': str(self.root / 'rt'), 'shared_workspace': True, 'indices': []},
            'gpu16': {'base': str(self.root / 'rt'), 'local_base': str(self.root / 'rt'), 'shared_workspace': True, 'indices': [], 'python_bin': '/opt/rsi'},
        }
        self.pool = load_sched('dynamic_gpu_pool_test', {
            'RSI_GPU_REMOTE_POOLS': json.dumps(self.pools),
            'RSI_GPU_SCAN_HOSTS': 'gpu52,gpu03,gpu16',
            'RSI_GPU_POOL_POLICY': str(self.policy_path),
            'GPU_SCHED_STATE': str(self.root / 'shared-ledger.json'),
            'RSI_GPU_EVIDENCE_ROOT': str(self.root / 'evidence'),
        })

    def write_policy(self, data):
        self.policy_path.write_text(json.dumps(data, indent=2))

    def fake_cards(self, host):
        return [
            {'host': host, 'index': i, 'uuid': f'GPU-{host}-{i}', 'free_mib': 78000,
             'used_mib': 4, 'processes': [], 'utilization_percent': 0}
            for i in range(4)
        ]

    def test_hot_reload_pool_policy_updates_cards_hosts_and_prefer_order_without_reload(self):
        self.write_policy({
            'schema_version': 1,
            'prefer_hosts': ['gpu52', 'gpu03', 'gpu16'],
            'hosts': {
                'gpu52': {'enabled': True, 'indices': [0, 1], 'exclude_indices': []},
                'gpu03': {'enabled': True, 'indices': [0, 1], 'exclude_indices': []},
                'gpu16': {'enabled': False, 'indices': [0], 'exclude_indices': []},
            },
        })
        with patch.object(self.pool, '_nvidia', side_effect=self.fake_cards):
            scanned = self.pool.scan()
            self.assertEqual({(c['host'], c['index']) for c in scanned},
                             {('gpu52', 0), ('gpu52', 1), ('gpu03', 0), ('gpu03', 1)})
            alloc1 = self.pool.allocate('job-1', 20000, time.time() + 60, avoid_shared=True, cid='ws-1')
            self.assertEqual(alloc1['status'], 'reserved')
            self.assertEqual(alloc1['host'], 'gpu52')

            # Hot-update policy without reloading module: disable gpu52, restrict gpu03 to [2], enable gpu16:[3]
            self.write_policy({
                'schema_version': 1,
                'prefer_hosts': ['gpu03', 'gpu16'],
                'hosts': {
                    'gpu52': {'enabled': False, 'indices': [0, 1]},
                    'gpu03': {'enabled': True, 'indices': [1, 2], 'exclude_indices': [1]},
                    'gpu16': {'enabled': True, 'indices': [3]},
                },
            })
            scanned2 = self.pool.scan()
            self.assertEqual({(c['host'], c['index']) for c in scanned2}, {('gpu03', 2), ('gpu16', 3)})
            alloc2 = self.pool.allocate('job-2', 20000, time.time() + 60, avoid_shared=True, cid='ws-2')
            self.assertEqual((alloc2['host'], alloc2['index']), ('gpu03', 2))

            # Malformed policy fails closed (admits zero cards)
            self.policy_path.write_text('{bad json')
            err_cards = self.pool.scan()
            self.assertEqual(err_cards[0]['host'], 'pool-policy')
            self.assertIn('error', err_cards[0])
            alloc3 = self.pool.allocate('job-3', 20000, time.time() + 60, avoid_shared=True, cid='ws-3')
            self.assertEqual(alloc3['status'], 'queued_no_card')

    def test_uuid_matching_prevents_collision_across_host_label_aliases(self):
        ledger = self.root / 'alias-ledger.json'
        pool_a = load_sched('alias_pool_a', {
            'RSI_GPU_REMOTE_POOLS': json.dumps({'gpu03': {'host': '172.28.4.3', 'base': '/rt-a', 'indices': [0]}}),
            'RSI_GPU_SCAN_HOSTS': 'gpu03',
            'GPU_SCHED_STATE': str(ledger),
        })
        pool_b = load_sched('alias_pool_b', {
            'RSI_GPU_REMOTE_POOLS': json.dumps({'gpu3': {'host': '172.28.4.3', 'base': '/rt-b', 'indices': [0]}}),
            'RSI_GPU_SCAN_HOSTS': 'gpu3',
            'GPU_SCHED_STATE': str(ledger),
        })
        card_a = {'host': 'gpu03', 'index': 0, 'uuid': 'GPU-PHYS-000', 'free_mib': 78000, 'used_mib': 4, 'processes': [], 'utilization_percent': 0}
        card_b = {'host': 'gpu3', 'index': 0, 'uuid': 'GPU-PHYS-000', 'free_mib': 78000, 'used_mib': 4, 'processes': [], 'utilization_percent': 0}
        with patch.object(pool_a, '_nvidia', return_value=[card_a]):
            r1 = pool_a.allocate('job-a', 50000, time.time() + 60, avoid_shared=True, cid='ws-a')
        self.assertEqual(r1['status'], 'reserved')
        with patch.object(pool_b, '_nvidia', return_value=[card_b]):
            r2 = pool_b.allocate('job-b', 10000, time.time() + 60, avoid_shared=False, cid='ws-b')
            r3 = pool_b.allocate('job-c', 10000, time.time() + 60, avoid_shared=True, cid='ws-c')
        self.assertEqual(r2['status'], 'queued_no_card')
        self.assertEqual(r3['status'], 'queued_no_card')

    def test_idle_vram_threshold_and_na_compute_apps_retention(self):
        self.write_policy({'schema_version': 1, 'hosts': {'gpu52': {'enabled': True, 'indices': [0, 1]}}})
        cards = [
            {'host': 'gpu52', 'index': 0, 'uuid': 'GPU-BUSY-VRAM', 'free_mib': 70000, 'used_mib': 2048, 'processes': [], 'utilization_percent': 0},
            {'host': 'gpu52', 'index': 1, 'uuid': 'GPU-IDLE-4MIB', 'free_mib': 78000, 'used_mib': 4, 'processes': [], 'utilization_percent': 0},
        ]
        with patch.object(self.pool, '_nvidia', return_value=cards):
            alloc = self.pool.allocate('idle-pick', 20000, time.time() + 60, avoid_shared=True, cid='ws-idle')
            self.assertEqual((alloc['status'], alloc['index']), ('reserved', 1))
            # Card 0 has used_mib=2048 >= 512, must be rejected under avoid_shared=True
            alloc2 = self.pool.allocate('reject-busy', 20000, time.time() + 60, avoid_shared=True, cid='ws-busy')
            self.assertEqual(alloc2['status'], 'queued_no_card')

        # Verify SNAPSHOT script preserves compute-apps rows whose used_memory is [N/A]
        stub = (
            "import subprocess, sys\n"
            "def fake_check_output(cmd, text=True):\n"
            "    if any('query-compute-apps' in x for x in cmd):\n"
            "        return 'GPU-X, 999999, [N/A]\\n'\n"
            "    return '0, GPU-X, NVIDIA A100, 1000, 80000, 79000, 0\\n'\n"
            "subprocess.check_output = fake_check_output\n"
            + self.pool.SNAPSHOT
        )
        proc = subprocess.run([sys.executable, '-c', stub], capture_output=True, text=True, check=True)
        parsed = json.loads(proc.stdout)
        self.assertEqual(len(parsed[0]['processes']), 1)
        self.assertEqual(parsed[0]['processes'][0]['pid'], 999999)
        self.assertTrue(parsed[0]['processes'][0]['mem_unknown'])

    def test_fair_fifo_waiter_queue_without_head_of_line_blocking(self):
        self.write_policy({
            'schema_version': 1,
            'prefer_hosts': ['gpu52', 'gpu16'],
            'hosts': {
                'gpu52': {'enabled': True, 'indices': [0]},
                'gpu16': {'enabled': True, 'indices': [0]},
            },
        })
        now = time.time()
        # 1) Single free card on gpu52: older waiter w1 gets priority over newer w2
        single_card = [{'host': 'gpu52', 'index': 0, 'uuid': 'GPU-52-0', 'free_mib': 78000, 'used_mib': 4, 'processes': [], 'utilization_percent': 0}]
        busy_card = [{**single_card[0], 'utilization_percent': 95}]
        with patch.object(self.pool, '_nvidia', side_effect=lambda h: busy_card if h == 'gpu52' else []):
            self.assertEqual(self.pool.allocate('w1', 40000, now + 120, avoid_shared=True, cid='ws-1', queued_epoch=now - 20)['status'], 'queued_no_card')
            self.assertEqual(self.pool.allocate('w2', 40000, now + 120, avoid_shared=True, cid='ws-2', queued_epoch=now - 5)['status'], 'queued_no_card')
        # Card frees up: w2 wakes up first and must yield (queued_fifo), then w1 claims it
        with patch.object(self.pool, '_nvidia', side_effect=lambda h: single_card if h == 'gpu52' else []):
            self.assertEqual(self.pool.allocate('w2', 40000, now + 120, avoid_shared=True, cid='ws-2', queued_epoch=now - 5)['status'], 'queued_fifo')
            r1 = self.pool.allocate('w1', 40000, now + 120, avoid_shared=True, cid='ws-1', queued_epoch=now - 20)
            self.assertEqual((r1['status'], r1['host'], r1['index']), ('reserved', 'gpu52', 0))

        # 2) No head-of-line blocking: w2 only wants 20G and gpu16 is free while w3 wants 70G (only gpu52 fits, busy)
        gpu16_small = [{'host': 'gpu16', 'index': 0, 'uuid': 'GPU-16-0', 'free_mib': 30000, 'used_mib': 4, 'processes': [], 'utilization_percent': 0}]
        with patch.object(self.pool, '_nvidia', side_effect=lambda h: single_card if h == 'gpu52' else gpu16_small):
            self.assertEqual(self.pool.allocate('w3-big', 70000, now + 120, avoid_shared=True, cid='ws-3', queued_epoch=now - 15)['status'], 'queued_no_card')
            r2 = self.pool.allocate('w2', 20000, now + 120, avoid_shared=True, cid='ws-2', queued_epoch=now - 5)
            self.assertEqual((r2['status'], r2['host'], r2['index']), ('reserved', 'gpu16', 0))

        # 3) Multi-card simultaneous claim: 2 free cards and 1 older waiter -> newer job immediately claims the 2nd card
        two_cards = [
            {'host': 'gpu52', 'index': 0, 'uuid': 'GPU-52-0', 'free_mib': 78000, 'used_mib': 4, 'processes': [], 'utilization_percent': 0},
            {'host': 'gpu52', 'index': 1, 'uuid': 'GPU-52-1', 'free_mib': 78000, 'used_mib': 4, 'processes': [], 'utilization_percent': 0},
        ]
        self.write_policy({'schema_version': 1, 'hosts': {'gpu52': {'enabled': True, 'indices': [0, 1]}}})
        self.pool.release('w1', ended={'kind': 'gpu52', 'rc': 0})
        with patch.object(self.pool, '_nvidia', side_effect=lambda h: two_cards if h == 'gpu52' else []):
            # w3-big is still queued (older), w4 (newer) should immediately grab the second card
            r4 = self.pool.allocate('w4-new', 40000, now + 120, avoid_shared=True, cid='ws-4', queued_epoch=now)
            self.assertEqual(r4['status'], 'reserved')
            self.assertEqual(r4['host'], 'gpu52')
            # And w3-big immediately gets the remaining card
            r3 = self.pool.allocate('w3-big', 70000, now + 120, avoid_shared=True, cid='ws-3', queued_epoch=now - 15)
            self.assertEqual(r3['status'], 'reserved')
            self.assertNotEqual(r3['index'], r4['index'])

        # 4) Dead waiter reaping & cancel cleanup
        state = self.pool._load()
        state.setdefault('waiters', {})['dead-w'] = {
            'job_id': 'dead-w', 'queued_epoch': 1, 'heartbeat_epoch': now,
            'deadline_epoch': now + 120, 'owner_pid': 99999999,
            'mib': 1000, 'avoid_shared': True, 'host': None, 'hosts': None, 'cid': 'ws-dead', 'resource_owner': None,
        }
        self.pool._save(state)
        cancel = self.root / 'cancel.json'
        self.pool.release('w3-big', ended={'kind': 'gpu52', 'rc': 0})
        with patch.object(self.pool, '_nvidia', side_effect=lambda h: two_cards if h == 'gpu52' else []):
            # Dead waiter must be reaped rather than causing queued_fifo
            r5 = self.pool.allocate('w5-live', 40000, now + 120, avoid_shared=True, cid='ws-5', queued_epoch=now)
            self.assertEqual(r5['status'], 'reserved')
            self.assertNotIn('dead-w', self.pool._load().get('waiters', {}))
        # wait_alloc cleanup on cancel
        cancel.write_text('{}')
        res = self.pool.wait_alloc('w6-cancel', 40000, now + 60, poll=0.01, cancel_path=cancel)
        self.assertEqual(res['status'], 'stopped_while_queued')
        self.assertNotIn('w6-cancel', self.pool._load().get('waiters', {}))

    def test_local_gpu16_honors_mounts_json_and_python_bin_from_pool_config(self):
        rt = self.root / 'rt'
        rt.mkdir(parents=True)
        shared_py = self.root / 'shared-py'
        shared_py.write_text('#!/bin/sh\n')
        shared_data = self.root / 'shared-data'
        shared_data.mkdir()
        (rt / 'mounts.json').write_text(json.dumps([
            str(shared_data),
            {'source': str(shared_py), 'target': '/opt/rsi/python3'},
            {'source': str(self.root / 'missing-optional'), 'target': '/opt/missing', 'optional': True},
        ]))
        work = self.root / 'ws-local'
        (work / 'control').mkdir(parents=True)
        (work / 'data').mkdir()
        (work / 'artifacts/deps').mkdir(parents=True)
        env_prefix = self.root / 'host-env'
        (env_prefix / 'bin').mkdir(parents=True)
        (env_prefix / 'bin/python').write_text('#!/bin/sh\n')
        fake_rt = SimpleNamespace(PYTHON=env_prefix, ENV=env_prefix, EXTRA_ENV=env_prefix, UV=env_prefix, HERE=self.root)
        fake_proc = SimpleNamespace(pid=4321, poll=lambda: 0, wait=lambda timeout=None: 0)
        ev = self.root / 'ev-local'
        alloc = {'index': 0, 'mib': 2048, 'uuid': 'GPU-16-0', 'local_deployment': self.pools['gpu16']}
        with patch.object(self.pool, '_runtime', return_value=fake_rt), \
             patch.object(self.pool.subprocess, 'Popen', return_value=fake_proc), \
             patch.object(self.pool, '_mark_started'), \
             patch.object(self.pool, 'release', return_value={'status': 'released'}):
            self.pool._local('j-local', alloc, ['python3', 'train.py'], work, ev, time.time() + 30, None)
        ns_cfg = json.loads((ev / 'namespace.json').read_text())
        self.assertEqual(ns_cfg['python_bin'], '/opt/rsi')
        self.assertIn(str(shared_data), ns_cfg['readonly'])
        self.assertIn({'source': str(shared_py), 'target': '/opt/rsi/python3'}, ns_cfg['readonly'])
        self.assertNotIn({'source': str(self.root / 'missing-optional'), 'target': '/opt/missing'}, ns_cfg['readonly'])
        self.assertIn(str((work / 'artifacts/deps').resolve()), ns_cfg['readonly'])

    def test_baseline_requests_passes_binding_gpu_hosts_when_request_host_omitted(self):
        from rsi_ml.baseline_requests import process_gpu
        work = self.root / 'ws-multi'
        (work / 'control').mkdir(parents=True)
        (work / 'data').mkdir()
        (work / 'control/BASELINE_SUPPORT.json').write_text(json.dumps({
            'competition': 'example', 'direction': 'higher', 'deadline_epoch': time.time() + 60,
            'gpu_mib': 2048, 'gpu_hosts': ['gpu52', 'gpu03'], 'gpu_avoid_shared': True,
        }))
        (work / 'GPU_REQUEST.json').write_text(json.dumps({
            'id': 'req-multi', 'command': ['python3', 'train.py'], 'mib': 1024,
        }))
        seen = []
        def fake_route(job_id, mib, command, **kwargs):
            seen.append(kwargs)
            return {'turn': {'completed': True}}
        receipt = process_gpu(work, route=fake_route)
        self.assertEqual(receipt['status'], 'completed')
        self.assertIsNone(seen[0]['host'])
        self.assertEqual(seen[0]['hosts'], ['gpu52', 'gpu03'])

    def test_resources_and_preflight_honor_dynamic_pool_policy_and_shared_ledger(self):
        from rsi_ml import resources as r
        from rsi_ml import preflight as pf
        self.write_policy({
            'schema_version': 1,
            'hosts': {
                'gpu52': {'enabled': True, 'indices': [0, 2], 'exclude_indices': [2]},
                'gpu03': {'enabled': False, 'indices': [0]},
                'gpu16': {'enabled': True, 'indices': [1]},
            },
        })
        ledger_path = self.root / 'shared-ledger.json'
        ledger_path.write_text(json.dumps({
            'reservations': {
                'other-job': {'host': 'gpu52', 'index': 0, 'mib': 40000, 'active': True, 'deadline_epoch': time.time() + 300}
            }
        }))
        work = self.root / 'ws-res'
        (work / 'control').mkdir(parents=True)
        (work / 'control/BASELINE_SUPPORT.json').write_text(json.dumps({
            'deadline_epoch': time.time() + 60, 'gpu_mib': 40000, 'gpu_hosts': ['gpu52', 'gpu03', 'gpu16'],
        }))
        registry = {'hosts': {'gpu52': {'ssh': 'fixture52'}, 'gpu03': {'ssh': 'fixture03'}, 'gpu16': {}}}
        seen_cmds = []
        def fake_run(cmd, **kw):
            seen_cmds.append(cmd)
            return SimpleNamespace(returncode=0, stdout='0, H100, 80000, 78000, 0\n')
        env = {
            'RSI_GPU_REMOTE_POOLS': json.dumps(self.pools),
            'RSI_GPU_SCAN_HOSTS': 'gpu52,gpu03,gpu16',
            'RSI_GPU_POOL_POLICY': str(self.policy_path),
            'GPU_SCHED_STATE': str(ledger_path),
        }
        with patch.dict(os.environ, env, clear=False), patch.object(r.subprocess, 'run', side_effect=fake_run):
            status = r.resource_status(work, registry)
        hosts_probed = {g['host'] for g in status['authorized_gpu_pool']}
        self.assertEqual(hosts_probed, {'gpu52', 'gpu16'})
        self.assertEqual(len(status['active_pool_leases']), 1)
        self.assertEqual(status['active_pool_leases'][0]['host'], 'gpu52')

        # Preflight validates RSI_GPU_POOL_POLICY
        env_file = self.root / 'service_env.json'
        env_file.write_text(json.dumps({'RSI_GPU_POOL_POLICY': str(self.policy_path), 'RSI_GPU_REMOTE_POOLS': {}}))
        startpoint = self.root / 'sp'; startpoint.mkdir()
        p_dir = self.root / 'p'; p_dir.mkdir()
        m_dir = self.root / 'm'; m_dir.mkdir()
        fake_py = self.root / 'py'; fake_py.write_text('#!/bin/sh\n'); fake_py.chmod(0o755)
        cfg_path = self.root / 'cfg.json'
        cfg = {
            'condition': 'D', 'backend': 'native', 'model': {'name': 'm'},
            'budget': {'deadline_epoch': time.time() + 300, 'max_output_tokens': 1024, 'gpu_seconds': 60},
            'inputs': {'p_path': str(p_dir), 'm_path': str(m_dir)},
            'task': {'startpoint': str(startpoint)},
            'native': {'host_source': str(ROOT), 'python': str(fake_py), 'claude': str(fake_py)},
            'mcp': {'host_environment_file': str(env_file), 'binding': {'gpu_seconds_budget': 60, 'gpu_mib': 2048}},
        }
        cfg_path.write_text(json.dumps(cfg))
        ok_rep = pf.check(cfg_path, work, native=False)
        self.assertNotIn('gpu_pool_policy', ok_rep['blockers'])
        self.policy_path.write_text('not-json')
        bad_rep = pf.check(cfg_path, work, native=False)
        self.assertIn('gpu_pool_policy', bad_rep['blockers'])

    def test_local_gpu16_route_resume_returns_terminal_result_and_never_reuses_released_lease(self):
        self.write_policy({'schema_version': 1, 'hosts': {'gpu16': {'enabled': True, 'indices': [0]}}})
        work = self.root / 'ws-resume-local'
        (work / 'control').mkdir(parents=True)
        (work / 'data').mkdir()
        (work / 'artifacts/deps').mkdir(parents=True)
        env_prefix = self.root / 'host-env-r'
        (env_prefix / 'bin').mkdir(parents=True)
        (env_prefix / 'bin/python').write_text('#!/bin/sh\n')
        fake_rt = SimpleNamespace(PYTHON=env_prefix, ENV=env_prefix, EXTRA_ENV=env_prefix, UV=env_prefix, HERE=self.root)
        fake_card = [{'host': 'gpu16', 'index': 0, 'uuid': 'GPU-16-0', 'free_mib': 78000, 'used_mib': 4, 'processes': [], 'utilization_percent': 0}]
        deadline = time.time() + 120
        launch_calls = []

        def fake_popen(*args, **kwargs):
            launch_calls.append(args)
            return SimpleNamespace(pid=43210, poll=lambda: 0, wait=lambda timeout=None: 0)

        with patch.object(self.pool, '_runtime', return_value=fake_rt), \
             patch.object(self.pool, '_nvidia', side_effect=lambda h: fake_card if h == 'gpu16' else []), \
             patch.object(self.pool.subprocess, 'Popen', side_effect=fake_popen):
            # 1) First route() runs _local once, releases lease, writes terminal RESULT.json
            r1 = self.pool.route('j-resume-1', 4096, ['python3', 'train.py'], deadline_epoch=deadline, workspace=work, host='gpu16')
            self.assertTrue(r1.get('terminal'))
            self.assertEqual(r1['local']['rc'], 0)
            self.assertEqual(len(launch_calls), 1)
            self.assertFalse(self.pool.binding('j-resume-1')['active'])

            # 2) Re-entering route() with identical request MUST return terminal RESULT.json without relaunching
            r2 = self.pool.route('j-resume-1', 4096, ['python3', 'train.py'], deadline_epoch=deadline, workspace=work, host='gpu16')
            self.assertEqual(len(launch_calls), 1)
            self.assertTrue(r2.get('terminal'))

            # 3) Even if RESULT.json were missing while local GPU16 lease is already released (active=False),
            #    route() MUST NOT reuse the released lease OR crash in wait_alloc() with "Job ID already used";
            #    it must write and return a terminal already_released local RESULT.json without relaunching.
            (self.pool.EVIDENCE_ROOT / 'j-resume-1' / 'RESULT.json').unlink()
            with patch.object(self.pool, 'wait_alloc', side_effect=AssertionError('must not re-allocate released GPU16 job')):
                r3 = self.pool.route('j-resume-1', 4096, ['python3', 'train.py'], deadline_epoch=deadline, workspace=work, host='gpu16')
            self.assertEqual(len(launch_calls), 1)
            self.assertTrue(r3.get('terminal'))
            self.assertEqual(r3['release']['status'], 'already_released')
            self.assertEqual(r3['local']['rc'], 0)
            self.assertTrue((self.pool.EVIDENCE_ROOT / 'j-resume-1' / 'RESULT.json').is_file())

    def test_remote_reaped_finished_job_is_collected_read_only_on_route_resume(self):
        self.write_policy({'schema_version': 1, 'hosts': {'gpu52': {'enabled': True, 'indices': [0]}}})
        work = self.root / 'rt/workspaces/ws-resume-remote'
        (work / 'control').mkdir(parents=True)
        (work / 'data').mkdir()
        (self.root / 'rt/data').mkdir(parents=True, exist_ok=True)
        deadline = time.time() + 120
        job_id = 'j-rem-reaped'
        # Simulate prior reservation that remote watchdog reaped (active=False, rc=0) before POOL_RESULT.json wrote
        with patch.object(self.pool, '_nvidia', side_effect=lambda h: self.fake_cards('gpu52') if h == 'gpu52' else []):
            alloc = self.pool.allocate(job_id, 4096, deadline, host='gpu52', cid=work.name)
        self.assertEqual(alloc['status'], 'reserved')
        self.pool.release(job_id, ended={'kind': 'gpu52', 'rc': 0, 'reason': 'remote_finished_after_controller_exit'})
        self.assertFalse(self.pool.binding(job_id)['active'])

        # Pre-seed matching REQUEST.json without POOL_RESULT.json
        ev = self.pool.EVIDENCE_ROOT / job_id
        ev.mkdir(parents=True, exist_ok=True)
        req = dict(
            job_id=job_id, mib=4096, command=['python3', 'train.py'], workspace=str(work.resolve()),
            data_view=None, deadline_epoch=deadline, host='gpu52', push_paths=[],
            outputs=['out.txt'], avoid_shared=False, prefer_whole=True,
        )
        (ev / 'REQUEST.json').write_text(json.dumps(req, indent=2) + '\n')

        ops = []

        class FakeRemoteGPU:
            def __init__(self, settings, workspace, evidence):
                self.settings = settings

            def handle(self, payload):
                ops.append(payload['op'])
                if payload['op'] == 'status':
                    return {'ok': True, 'ActiveState': 'inactive', 'ExecMainStatus': '0'}
                if payload['op'] == 'logs':
                    return {'ok': True, 'stdout': 'remote-done-log\n', 'stderr': ''}
                if payload['op'] == 'pull':
                    return {'ok': True, 'pulled': list(payload.get('paths') or [])}
                raise AssertionError(f"Unexpected mutating op during read-only collection: {payload}")

        with patch('rsi_ml.remote_gpu.RemoteGPU', FakeRemoteGPU), \
             patch.object(self.pool, 'wait_alloc', side_effect=AssertionError('must not re-allocate reaped remote job')):
            res = self.pool.route(
                job_id, 4096, ['python3', 'train.py'], deadline_epoch=deadline,
                workspace=work, host='gpu52', outputs=['out.txt'],
            )
        self.assertTrue(res['terminal'])
        self.assertTrue(res['turn']['completed'])
        self.assertEqual(ops, ['status', 'logs', 'pull'])
        self.assertEqual((ev / 'stdout.log').read_text(), 'remote-done-log\n')
        self.assertTrue((ev / 'POOL_RESULT.json').is_file())


if __name__ == '__main__':
    unittest.main()
