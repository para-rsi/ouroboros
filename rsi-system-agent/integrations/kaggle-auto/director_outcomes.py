"""Terminal evidence tags, separate from researcher claims and future U updates."""


TERMINAL = {'completed', 'refuted', 'failed', 'blocked', 'budget_exhausted', 'stopped'}


def outcome_tags(result, *, controller_reason=None, delivery_required=False):
    def tags(group, code, usable=False, source='SYSTEM_PROBE'):
        return {'outcome_group':group, 'reason_code':code,
                'tag_source':source, 'usable_for_u':usable}
    if controller_reason == 'User stop requested' or result.get('host_intervention'):
        return tags('OPS', 'OPS_INTERVENED')
    feedback = result.get('host_feedback') or {}
    if feedback.get('reason_code') in ('EVALUATION_LABEL_LEAKAGE','EVALUATION_INVALID'):
        return tags('EVALUATION', feedback['reason_code'])
    delivery = result.get('delivery_validation')
    if isinstance(delivery,dict) and delivery.get('valid') is False:
        return tags('DELIVERY', delivery.get('reason_code','GATE_INCOMPLETE'))
    cleanup = result.get('resource_cleanup') or {}
    if cleanup.get('unknown_jobs',0):
        return tags('INFRA_CTRL','GPU_CLEANUP_UNKNOWN')
    if result.get('status') == 'completed':
        if (result.get('host_evaluation') and
                (not delivery_required or (delivery or {}).get('valid') is True)):
            return tags('SCIENCE','SCI_HOST_VALIDATED',True)
        if result.get('raw_records') and isinstance((result.get('evaluation') or {}).get('results'),dict):
            # Eligible for trace inspection, not an automatically validated rule.
            return tags('SCIENCE','SCI_REPORTED_RESULT',True,'RESEARCHER_RETURN')
        return tags('RESEARCH','INSUFFICIENT_RECORDED_EVIDENCE',source='RESEARCHER_RETURN')
    if result.get('status') == 'refuted':
        return tags('SCIENCE', 'SCI_HYPOTHESIS_REFUTED', True, 'RESEARCHER_RETURN')
    if result.get('native_interruption') == 'output_length':
        return tags('INFRA_CTRL','CTRL_OUTPUT_TRUNCATED')
    if result.get('budget_denial'):
        return tags('LIMIT','CTRL_ALLOCATION_LIMIT')
    stop = result.get('host_stop_reason')
    if stop in ('allocation_deadline','original_deadline','research_window_closed'):
        return tags('LIMIT','CTRL_TIME_WINDOW')
    if stop == 'Director stopped this line':
        return tags('RESEARCH_CONTROL','DIRECTOR_STOPPED_LINE')
    if stop == 'Controller closed the run':
        return tags('INFRA_CTRL','CONTROLLER_CLOSED')
    if result.get('host_evaluation_error'):
        return tags('EVALUATION','HOST_EVALUATION_FAILED')
    if result.get('native_exit_code') not in (None,0):
        return tags('INFRA_CTRL','NATIVE_EXECUTION_FAILED')
    if result.get('status') == 'blocked':
        return tags('BLOCKED','REPORTED_RESOURCE_BLOCKER',source='RESEARCHER_RETURN')
    if result.get('status') == 'budget_exhausted':
        return tags('LIMIT','REPORTED_LIMIT',source='RESEARCHER_RETURN')
    return tags('UNKNOWN','UNRESOLVED_FAILURE',source='RESEARCHER_RETURN')


def failure(task_id, reason, status='failed'):
    return {'schema_version': 1, 'task_id': task_id, 'status': status,
            'conclusion': '', 'reason': reason, 'evidence_level': 'execution_failure',
            'evaluation': {'config': None, 'results': None}, 'negative_findings': [],
            'artifacts': [], 'raw_records': [], 'candidate': None}
