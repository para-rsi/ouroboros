"""Thin role/schema/CLI adapter to the decoupled Research Host executable."""
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from rsi_agent.bridge import write_json

TOOLS = {'director': 'Read,Bash', 'executor': 'Read,Edit,Bash'}


def host_cli_command(host_source, operation, *args, host_python=None):
    return [
        str(host_python or sys.executable),
        '-B',
        str(Path(host_source) / 'rsi-host'),
        operation,
        *args,
    ]


def terminate_host_tree(host_source, pid, host_python=None):
    if not host_source or not (Path(host_source) / 'rsi-host').is_file():
        return False
    subprocess.run(
        host_cli_command(host_source, 'terminate-tree', '--pid', str(pid), host_python=host_python),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return True


def run_native_turn(host_source, request, evidence, host_python=None):
    evidence_dir = Path(evidence)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    request_path = evidence_dir / 'NATIVE_REQUEST.json'
    write_json(request_path, request)
    process = subprocess.Popen(
        host_cli_command(host_source, 'native-turn', '--request', str(request_path), host_python=host_python),
    )
    try:
        return process.wait()
    except BaseException:
        if process.poll() is None:
            if not terminate_host_tree(host_source, process.pid, host_python=host_python):
                process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        raise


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
    return run_native_turn(
        spec['native']['host_source'],
        request,
        spec['evidence'],
        host_python=spec['native'].get('host_python'),
    )


if __name__ == '__main__':
    def interrupted(*_):
        raise SystemExit(130)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    raise SystemExit(run(json.loads(Path(sys.argv[1]).read_text())))
