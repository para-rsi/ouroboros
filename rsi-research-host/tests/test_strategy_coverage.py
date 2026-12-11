import copy
import json
from pathlib import Path
import sys
import unittest

from rsi_ml.candidate_evaluation import StrategyCoverageError, evaluate, validate_strategy_coverage
import test_candidate_evaluation as fixtures


class StrategyCoverageTests(unittest.TestCase):
    policy = {'minimum_usable_fraction':.95}

    def counts(self, eligible, attempted=None, parsed=None, usable=None):
        attempted = eligible if attempted is None else attempted
        parsed = attempted if parsed is None else parsed
        usable = parsed if usable is None else usable
        return dict(eligible=eligible, attempted=attempted, parsed=parsed, usable=usable,
                    fallback=eligible-usable, changed=0)

    def result(self):
        return {'declared_strategies':['new-route'], 'strategy_coverage':[{'id':'new-route','development':self.counts(5),
                                    'test':self.counts(8)}]}

    def test_only_eligible_rows_are_the_denominator_and_changes_are_not_required(self):
        result = validate_strategy_coverage(self.result(), self.policy)
        self.assertEqual(result['strategies'][0]['test']['usable_fraction'], 1)
        self.assertEqual(result['strategies'][0]['test']['changed'], 0)

    def test_complete_prediction_tables_cannot_hide_zero_test_strategy_coverage(self):
        result = self.result()
        result.update(valid=True, delivery_valid=1, test_rows=3498)
        result['strategy_coverage'][0]['test'] = self.counts(2068, 0, 0, 0)
        with self.assertRaisesRegex(StrategyCoverageError, 'new-route:test usable 0/2068'):
            validate_strategy_coverage(result, self.policy)

    def test_successive_losses_are_measured_as_usable_over_eligible(self):
        result = self.result()
        result['strategy_coverage'][0]['test'] = self.counts(400, 380, 361, 361)
        with self.assertRaisesRegex(StrategyCoverageError, '361/400'):
            validate_strategy_coverage(result, self.policy)

    def test_host_counts_are_required_not_self_reported_success_flags(self):
        for result in ({'strategy_coverage_valid':True}, {'strategy_coverage':[]},
                       {'strategy_coverage':[{'id':'route','development':{'fraction':1},'test':{'fraction':1}}]}):
            with self.subTest(result=result), self.assertRaises(StrategyCoverageError):
                validate_strategy_coverage(result, self.policy)

    def test_zero_eligible_rows_are_explicit_not_a_forced_equal_trigger_rate(self):
        result = self.result(); result['strategy_coverage'][0]['test'] = self.counts(0)
        checked = validate_strategy_coverage(result, self.policy)
        self.assertIsNone(checked['strategies'][0]['test']['usable_fraction'])

    def test_a_route_without_cache_cannot_be_omitted_from_the_coverage_report(self):
        result=self.result();result['declared_strategies'].append('missing-image-route')
        with self.assertRaisesRegex(StrategyCoverageError,'every declared strategy'):
            validate_strategy_coverage(result,self.policy)

    def test_inconsistent_fallback_counts_and_duplicate_route_ids_are_rejected(self):
        result = self.result(); result['strategy_coverage'][0]['test']['fallback'] = 1
        with self.assertRaisesRegex(StrategyCoverageError, 'Fallback'):
            validate_strategy_coverage(result, self.policy)
        result = self.result(); result['strategy_coverage'] *= 2
        with self.assertRaisesRegex(StrategyCoverageError, 'unique'):
            validate_strategy_coverage(result, self.policy)

    def fixture(self):
        f = fixtures.CandidateEvaluationTests('test_incomplete_delivery_preserves_the_host_development_score')
        f.setUp(); self.addCleanup(f.doCleanups)
        return f

    def request(self, f, coverage):
        settings = f.delivery_settings(); settings['coverage_policy'] = self.policy
        value = {'valid':True, 'delivery_valid':1, **coverage}
        settings['command'] = [sys.executable, '-c',
            'import json,sys;json.dump('+repr(value)+',open(sys.argv[1],"w"))', '{output}']
        return {**f.request(), 'delivery_candidate':str(f.delivery()), 'delivery_validation':settings}

    def test_actual_evaluation_entry_keeps_dev_score_but_rejects_missing_coverage(self):
        f = self.fixture()
        receipt = evaluate(self.request(f, {}))
        self.assertEqual(receipt['value'], 27)
        self.assertFalse(receipt['delivery']['valid'])
        self.assertEqual(receipt['delivery']['reason_code'], 'DELIVERY_STRATEGY_COVERAGE')

    def test_delivery_receipt_binds_policy_and_cannot_reuse_old_qualification(self):
        f = self.fixture(); request = self.request(f, self.result())
        first = evaluate(request)
        self.assertTrue(first['delivery']['valid'])
        self.assertTrue(evaluate(request)['delivery']['valid'])
        request['delivery_validation']['coverage_policy'] = {'minimum_usable_fraction':1.0}
        rejected = evaluate(request)
        self.assertFalse(rejected['delivery']['valid'])
        self.assertIn('different strategy coverage policy', rejected['delivery']['reason'])

