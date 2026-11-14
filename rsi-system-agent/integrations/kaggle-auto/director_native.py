"""Thin role/schema adapter to the existing Research Host native executor."""
import importlib
import json
from pathlib import Path
import signal
import sys
import time

from rsi_agent.bridge import write_json

TOOLS = {'director': 'Read,Bash', 'executor': 'Read,Edit,Bash'}


def host_api(source):
    source = Path(source).resolve()
    sys.path.insert(0, str(source / 'src'))
    api = importlib.import_module('rsi_ml.native_execution')
    if api.ROOT != source:
        raise ValueError('A different Host source is already imported; use the explicit task Host')
    return api


def output_schema(role):
    string = {'type': 'string'}
    array = {'type': 'array', 'items': string}
    task = {'type': 'object', 'properties': {k: string for k in
        ('id', 'question', 'hypothesis', 'startpoint')}, 'required': [
        'id', 'question', 'hypothesis', 'startpoint', 'metrics', 'rules', 'budget', 'return_conditions', 'boundaries']}
    task['properties'].update({k: {} for k in ('metrics', 'rules', 'budget', 'return_conditions', 'boundaries')})
    task['properties']['followup_candidate_id']=string
    task['properties']['line_id']=string
    if role == 'director':
        properties = {'id': string, 'action': {'enum': ['dispatch', 'stop', 'wait', 'checkpoint', 'finish']},
                      'based_on_revision': {'type': 'integer'},
                      'reason': string, 'evidence_refs': array,
                      'tasks': {'type': 'array', 'items': task}, 'task_ids': array,
                      'candidate': {'type': ['object', 'null']},
                      'directions':{'type':'array','items':{'type':'object','properties':{
                          'id':string,'hypothesis':string,'expected_gain':string,'estimated_cost':{},'evidence_refs':array},
                          'required':['id','hypothesis','expected_gain','estimated_cost','evidence_refs']}},
                      'idle_rationale':{'type':['string','null']}}
        required = ['id', 'action', 'reason', 'evidence_refs', 'based_on_revision']
    else:
        properties = {'schema_version': {'const': 1}, 'task_id': string,
            'action': {'enum': ['checkpoint', 'finish']},
            'status': {'enum': ['completed', 'failed', 'blocked', 'budget_exhausted']},
            'conclusion': string, 'reason': string, 'evidence_level': string,
            'evaluation': {'type': 'object', 'properties': {'config': {}, 'results': {}}, 'required': ['config', 'results']},
            'negative_findings': array, 'artifacts': array, 'raw_records': array,
            'route_reviews': {'type':'array','items':{'type':'object','properties':{
                'claim':string,'investigated':array,'host_facts_relation':{'enum':['consistent','conflict','not_checked']},
                'remaining_unknowns':array},'required':['claim','investigated','host_facts_relation','remaining_unknowns']}},
            'next_plan': {'type':['string','null']},
            'plan_outcome': {'type':['object','null'],'properties':{'what_happened':string,
                'evidence_refs':array,'decision_changed':string}},
            'candidate': {'type': ['object', 'null']}}
        required = [key for key in properties if key not in ('action','route_reviews','plan_outcome')]
    return {'type': 'object', 'properties': properties, 'required': required}


def cli_options(spec):
    return {'model': spec['model'], 'tools': TOOLS[spec['role']], 'allowed_tools': TOOLS[spec['role']],
            'disallowed_tools': 'Agent,Task,TeamCreate,TeamDelete,SendMessage',
            'max_turns': spec['native'].get('max_turns', 48), 'max_output_tokens': spec['max_output_tokens'],
            'json_schema': output_schema(spec['role']), 'output_path': spec['output']}


def run(spec):
    if spec['backend'] == 'simulation':
        fixture = spec['fixture']
        time.sleep(fixture.get('delay_seconds', 0))
        if not fixture.get('omit_output'):
            write_json(spec['output'], fixture['output'])
        write_json(Path(spec['evidence']) / 'EXIT.json', {'exit_code': fixture.get('exit_code', 0), 'backend': 'simulation'})
        return fixture.get('exit_code', 0)
    request = {'schema_version': 1, 'workspace': spec['workspace'], 'evidence': spec['evidence'],
        'prompt': spec['prompt'], 'session': spec['session'], 'resume': spec.get('resume', False),
        'deadline_epoch': spec['deadline_epoch'], 'native': {**spec['native'], 'cpu_slot': spec['native'].get('cpu_slot', spec.get('cpu_slot', 0))},
        'cli': cli_options(spec), 'readonly': [*spec['readonly'], *spec['native'].get('readonly_paths', [])],
        'model_gateway': {'port': spec['gateway_port'], 'owner': spec['owner']},
        'expected_host_commit': spec.get('expected_host_commit'),
        'mcp': spec.get('mcp', {}), 'services': spec.get('services', []),
        'resource_registry': spec.get('resource_registry'), 'resource_references': spec.get('resource_references')}
    return host_api(spec['native']['host_source']).run_request(request)


if __name__ == '__main__':
    def interrupted(*_):
        raise SystemExit(130)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    raise SystemExit(run(json.loads(Path(sys.argv[1]).read_text())))
