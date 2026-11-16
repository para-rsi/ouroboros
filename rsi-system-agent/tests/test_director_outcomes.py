import unittest

from rsi_agent.director_outcomes import outcome_tags


class OutcomeTagTests(unittest.TestCase):
    def candidate(self):
        return {'status':'completed','host_evaluation':'host-receipt.json',
                'delivery_validation':{'valid':True}, 'native_exit_code':0,
                'conclusion':'Earlier OOM and label leakage were investigated and fixed.'}

    def test_recovered_errors_do_not_override_final_host_validation(self):
        result = self.candidate()
        result['native_exit_code'] = 1
        result['checkpoint_recovery'] = {'native_exit_code':1}
        tags = outcome_tags(result, delivery_required=True)
        self.assertEqual(tags['reason_code'],'SCI_HOST_VALIDATED')
        self.assertTrue(tags['usable_for_u'])

    def test_operator_intervention_overrides_a_good_candidate(self):
        tags = outcome_tags(self.candidate(), controller_reason='User stop requested')
        self.assertEqual(tags['reason_code'],'OPS_INTERVENED')
        self.assertFalse(tags['usable_for_u'])

    def test_coverage_and_missing_delivery_are_not_scientific_negatives(self):
        result = self.candidate()
        result['delivery_validation'] = {'valid':False,'reason_code':'DELIVERY_STRATEGY_COVERAGE'}
        tags = outcome_tags(result, delivery_required=True)
        self.assertEqual(tags['outcome_group'],'DELIVERY')
        self.assertEqual(tags['reason_code'],'DELIVERY_STRATEGY_COVERAGE')
        self.assertFalse(tags['usable_for_u'])

    def test_allocation_stop_does_not_claim_global_money_exhaustion(self):
        tags = outcome_tags({'status':'budget_exhausted','budget_denial':{
            'owner_api_usd_limit':1,'group_api_dollars':{'remaining_usd':25}}})
        self.assertEqual(tags['reason_code'],'CTRL_ALLOCATION_LIMIT')
        self.assertFalse(tags['usable_for_u'])

    def test_only_explicit_host_invalidity_labels_leakage(self):
        result = self.candidate()
        result['host_feedback'] = {'valid':False,'reason_code':'EVALUATION_LABEL_LEAKAGE'}
        tags = outcome_tags(result)
        self.assertEqual(tags['reason_code'],'EVALUATION_LABEL_LEAKAGE')
        self.assertFalse(tags['usable_for_u'])

    def test_completed_diagnostic_keeps_its_reported_evidence_scope(self):
        tags = outcome_tags({'status':'completed','raw_records':['analysis.json'],
                             'evaluation':{'results':{'n':52,'recovered':19}}})
        self.assertEqual(tags['reason_code'],'SCI_REPORTED_RESULT')
        self.assertEqual(tags['tag_source'],'RESEARCHER_RETURN')
        self.assertTrue(tags['usable_for_u'])

    def test_final_truncation_stays_out_of_u(self):
        tags = outcome_tags({'status':'failed','native_interruption':'output_length'})
        self.assertEqual(tags['reason_code'],'CTRL_OUTPUT_TRUNCATED')
        self.assertFalse(tags['usable_for_u'])

