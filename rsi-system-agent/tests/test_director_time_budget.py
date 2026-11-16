"""Time-only admission through the existing controller; no model or GPU calls."""
import copy
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import test_director as fixtures
from rsi_agent.bridge import write_json
from rsi_agent.director import validate


class TimeBudgetTests(unittest.TestCase):
    def fixture(self):
        f = fixtures.ControllerTests('test_live_view_updates_actual_budget_and_return_state')
        f.setUp()
        self.addCleanup(f.doCleanups)
        for key in ('model_requests', 'request_bytes', 'api_usd_limit'):
            f.config['budget'].pop(key, None)
        return f

    def controller(self, f):
        c = f.controller()
        self.addCleanup(c.budget.close)
        return c

    def test_native_S_I_D_accept_time_only_authorization(self):
        for condition in ('S', 'I', 'D'):
            with self.subTest(condition=condition):
                f = self.fixture()
                config = copy.deepcopy(f.config)
                config.update(condition=condition, backend='native',
                    delivery_reserve_seconds=5,
                    authorization_ref='synthetic time-only authorization',
                    native={'host_source':str(f.base), 'claude':sys.executable, 'python':sys.executable},
                    preflight_path=str(f.base/'PREFLIGHT.json'))
                if condition in ('S', 'I'):
                    config['max_executors'] = 1 if condition == 'S' else 2
                    config['independent_tasks'] = [f.task(str(i)) for i in range(config['max_executors'])]
                    config['selection'] = {'metric':'dev', 'mode':'max'}
                else:
                    config['closeout'] = {'seconds':5}
                write_json(config['preflight_path'], {'status':'untested', 'blockers':[],
                    'versions':{'host_source':str(f.base)}, 'checks':[{'name':'namespace','status':'pass'}] +
                    [{'name':'budget.'+k, 'status':'pass', 'evidence':v} for k,v in config['budget'].items()]})
                validate(config)

    def test_calls_and_bytes_are_metered_without_becoming_limits(self):
        f = self.fixture(); c = self.controller(f)
        for _ in range(30):
            self.assertIsNotNone(c.budget.reserve('research', 200000))
        self.assertFalse(c.budget.exhausted())
        self.assertEqual(c.budget.data['model_requests'], 30)
        self.assertEqual(c.budget.data['request_bytes'], 6000000)
        context = c.budget_context()
        self.assertIsNone(context['remaining']['model_requests'])
        self.assertIsNone(context['remaining']['request_bytes'])
        self.assertIsNone(c.research_progress()['remaining_request_fraction'])
        with patch('rsi_agent.director_budget.time.time', return_value=f.config['budget']['deadline_epoch']+1):
            self.assertTrue(c.budget.exhausted())

    def test_known_prices_are_metered_without_a_dollar_cap(self):
        f = self.fixture()
        f.config['api_pricing'] = {'fixture':{'source':'synthetic pricing', 'usage_semantics':'total_tokens',
            'input_usd_per_million':1, 'output_usd_per_million':2,
            'max_input_tokens':1000, 'max_output_tokens':256}}
        c = self.controller(f)
        row = c.budget.reserve('research', 10, max_output_tokens=256)
        c.budget.settle_api(row['api_reservation'], {'input_tokens':100, 'output_tokens':20}, 'responses')
        money = c.budget.api_dollars()
        self.assertFalse(money['enforced'])
        self.assertIsNone(money['limit_usd'])
        self.assertAlmostEqual(money['priced_usage_usd'], .00014)
        self.assertIsNotNone(c.budget.reserve('research', 10, model='unpriced-authorized-model'))

    def test_time_closeout_still_reserves_the_original_tail(self):
        f = self.fixture(); f.config['closeout'] = {'seconds':5}
        c = self.controller(f)
        with patch('rsi_agent.director_budget.time.time', return_value=f.config['budget']['deadline_epoch']-3):
            self.assertIsNone(c.budget.reserve('research', 1))
            self.assertEqual(c.budget.denied_reasons['research'], 'closeout_reserved')
            c.budget.owner_phases['closeout'] = 'closeout'
            self.assertIsNotNone(c.budget.reserve('closeout', 1))

    def test_independent_instances_use_time_without_invented_call_or_money_shares(self):
        f = self.fixture()
        f.config.update(condition='I', independent_tasks=[f.task('a'), f.task('b')],
                        selection={'metric':'dev','mode':'max'})
        c = self.controller(f)
        for task in f.config['independent_tasks']:
            c.dispatch(task)
        self.assertIsNone(c.research_progress('a')['remaining_model_requests'])
        for entry in c.state['tasks'].values():
            self.assertNotIn('api_usd_limit', entry['task']['budget'])
            self.assertNotIn('model_requests', entry['task']['budget'])

    def test_time_only_director_cannot_accidentally_reintroduce_owner_dollars(self):
        f = self.fixture(); c = self.controller(f)
        task = f.task('a'); task['budget']['api_usd_limit'] = 1
        with self.assertRaisesRegex(ValueError, 'Time-only'):
            c.dispatch(task)

    def test_group_gpu_balance_is_distinct_from_director_direct_job_permission(self):
        f = self.fixture(); c = self.controller(f)
        c.config['budget']['gpu_seconds'] = 100
        write_json(f.root/'control/GPU_BUDGET.json', {'jobs':{'executor-job':{
            'owner':'a','charged_seconds':5,'reserved_seconds':20}}})
        gpu = c.budget_context()['gpu_job_wall']
        self.assertEqual(gpu['group_remaining_seconds'], 75)
        self.assertEqual(gpu['director_direct_job_limit_seconds'], 0)

    def test_cpu_only_copy_cannot_keep_an_old_unbounded_or_positive_gpu_binding(self):
        for seconds in (None,100):
            with self.subTest(seconds=seconds):
                f=self.fixture();f.config['mcp']={'binding':{'gpu_mib':80000}}
                if seconds is not None:f.config['mcp']['binding']['gpu_seconds_budget']=seconds
                with self.assertRaisesRegex(ValueError,'CPU-only'):
                    validate(f.config)
                f.config['mcp']['binding']['gpu_seconds_budget']=0
                validate(f.config)

    def test_explicit_null_request_limits_mean_unlimited_for_group_and_owner(self):
        f=self.fixture();f.config['budget'].update(model_requests=None,request_bytes=None)
        c=self.controller(f)
        task=f.task('nullable');task['budget'].update(model_requests=None,request_bytes=None)
        c.dispatch(task)
        for _ in range(25):self.assertIsNotNone(c.budget.reserve('nullable',200000))
        self.assertIsNone(c.budget_context()['remaining']['model_requests'])
        self.assertFalse(c.budget.exhausted())

