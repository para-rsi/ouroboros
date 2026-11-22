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
    nullable_string = {'type': ['string', 'null']}
    nullable_int = {'type': ['integer', 'null']}
    nullable_number = {'type': ['number', 'null']}
    array = {'type': 'array', 'items': string}
    if role == 'director':
        task = {
            'type': 'object',
            'properties': {
                'id': string,
                'question': string,
                'hypothesis': string,
                'startpoint': string,
                'metrics': {
                    'type': 'object',
                    'properties': {
                        'primary': string,
                        'direction': string,
                        'threshold_reference': nullable_number,
                    },
                    'required': ['primary', 'direction', 'threshold_reference'],
                    'additionalProperties': False,
                },
                'rules': array,
                'budget': {
                    'type': 'object',
                    'properties': {
                        'seconds': {'type': 'integer'},
                        'gpu_seconds': {'type': 'integer'},
                        'api_usd_limit': nullable_number,
                        'model_requests': nullable_int,
                        'request_bytes': nullable_int,
                    },
                    'required': ['seconds', 'gpu_seconds', 'api_usd_limit', 'model_requests', 'request_bytes'],
                    'additionalProperties': False,
                },
                'return_conditions': array,
                'boundaries': array,
                'followup_candidate_id': nullable_string,
                'line_id': string,
                'executor_tier': nullable_string,
                'family': nullable_string,
                'deanchor': {'type': 'boolean'},
                'inspiration_ids': array,
            },
            'required': ['id', 'question', 'hypothesis', 'startpoint', 'metrics', 'rules',
                         'budget', 'return_conditions', 'boundaries', 'followup_candidate_id',
                         'line_id', 'executor_tier', 'family', 'deanchor', 'inspiration_ids'],
            'additionalProperties': False,
        }
        direction = {
            'type': 'object',
            'properties': {
                'id': string,
                'hypothesis': string,
                'expected_gain': string,
                'estimated_cost': string,
                'evidence_refs': array,
            },
            'required': ['id', 'hypothesis', 'expected_gain', 'estimated_cost', 'evidence_refs'],
            'additionalProperties': False,
        }
        candidate = {
            'anyOf': [
                {'type': 'null'},
                {
                    'type': 'object',
                    'properties': {'task_id': string, 'path': string},
                    'required': ['task_id', 'path'],
                    'additionalProperties': False,
                },
            ]
        }
        mid_submit = {
            'anyOf': [
                {'type': 'null'},
                {
                    'type': 'object',
                    'properties': {
                        'task_id': string,
                        'candidate': string,
                        'submission_csv': nullable_string,
                        'bundle_dir': nullable_string,
                    },
                    'required': ['task_id', 'candidate', 'submission_csv', 'bundle_dir'],
                    'additionalProperties': False,
                },
            ]
        }
        properties = {
            'id': string,
            'action': {'type': 'string', 'enum': ['dispatch', 'stop', 'wait', 'checkpoint', 'finish']},
            'based_on_revision': {'type': 'integer'},
            'reason': string,
            'evidence_refs': array,
            'tasks': {'type': 'array', 'items': task},
            'task_ids': array,
            'candidate': candidate,
            'directions': {'type': 'array', 'items': direction},
            'idle_rationale': nullable_string,
            'mid_submit': mid_submit,
        }
        required = list(properties.keys())
        return {'type': 'object', 'properties': properties, 'required': required, 'additionalProperties': False}
    else:
        shared_artifact = {
            'type': 'object',
            'properties': {'name': string, 'path': string},
            'required': ['name', 'path'],
            'additionalProperties': False,
        }
        properties = {
            'schema_version': {'type': 'integer', 'enum': [1]},
            'task_id': string,
            'action': {'type': 'string', 'enum': ['checkpoint', 'finish']},
            'status': {'type': 'string', 'enum': ['completed', 'failed', 'blocked', 'budget_exhausted']},
            'conclusion': string,
            'reason': string,
            'evidence_level': string,
            'evaluation': {
                'type': 'object',
                'properties': {
                    'config': {
                        'type': 'object',
                        'properties': {'metric': string, 'mode': string, 'notes': string},
                        'required': ['metric', 'mode', 'notes'],
                        'additionalProperties': False,
                    },
                    'results': {
                        'type': 'object',
                        'properties': {'dev_score': nullable_number, 'summary': string},
                        'required': ['dev_score', 'summary'],
                        'additionalProperties': False,
                    },
                },
                'required': ['config', 'results'],
                'additionalProperties': False,
            },
            'negative_findings': array,
            'artifacts': array,
            'raw_records': array,
            'route_reviews': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'properties': {
                        'claim': string,
                        'investigated': array,
                        'host_facts_relation': {'type': 'string', 'enum': ['consistent', 'conflict', 'not_checked']},
                        'remaining_unknowns': array,
                    },
                    'required': ['claim', 'investigated', 'host_facts_relation', 'remaining_unknowns'],
                    'additionalProperties': False,
                },
            },
            'next_plan': nullable_string,
            'plan_outcome': {
                'anyOf': [
                    {'type': 'null'},
                    {
                        'type': 'object',
                        'properties': {'what_happened': string, 'evidence_refs': array, 'decision_changed': string},
                        'required': ['what_happened', 'evidence_refs', 'decision_changed'],
                        'additionalProperties': False,
                    },
                ]
            },
            'candidate': {
                'anyOf': [
                    {'type': 'null'},
                    {
                        'type': 'object',
                        'properties': {'path': string, 'delivery_path': nullable_string},
                        'required': ['path', 'delivery_path'],
                        'additionalProperties': False,
                    },
                ]
            },
            'shared_artifacts': {'type': 'array', 'items': shared_artifact},
            'family': nullable_string,
        }
        required = list(properties.keys())
        return {'type': 'object', 'properties': properties, 'required': required, 'additionalProperties': False}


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
    clean_readonly_paths = [
        {k: v for k, v in item.items() if k != 'anchor'} if isinstance(item, dict) else item
        for item in spec['native'].get('readonly_paths', [])
    ]
    request = {'schema_version': 1, 'workspace': spec['workspace'], 'evidence': spec['evidence'],
        'prompt': spec['prompt'], 'session': spec['session'], 'resume': spec.get('resume', False),
        'deadline_epoch': spec['deadline_epoch'], 'native': {**spec['native'], 'readonly_paths': clean_readonly_paths, 'cpu_slot': spec['native'].get('cpu_slot', spec.get('cpu_slot', 0))},
        'cli': cli_options(spec), 'readonly': [*spec['readonly'], *clean_readonly_paths],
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
