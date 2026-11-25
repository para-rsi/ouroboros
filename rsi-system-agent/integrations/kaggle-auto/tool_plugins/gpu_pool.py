"""GPU pool & resource discovery MCP tool plugin (includes gpu_control wait_seconds)."""
from pathlib import Path
import time
import uuid

from rsi_agent.tool_plugins.base import (
    A, I, S, ToolPlugin, file_queue_request, read_json_or_empty, schema,
)


class GpuPoolToolPlugin(ToolPlugin):
    name = 'gpu_pool'

    def tool_schemas(self):
        return [
            {'name': 'gpu_run', 'description': 'Request/poll an owned job. host selects the registered machine/environment; threads and memory_gib allocate from the shared GPU-job group. Reuse id.',
             'inputSchema': schema({'id': S, 'command': A, 'mib': I, 'seconds': I, 'host': S, 'threads': I, 'memory_gib': I, 'push_paths': A, 'outputs': A}, ['id', 'command'])},
            {'name': 'gpu_control', 'description': 'Inspect logs/status or stop an owned registered job. For action=status on long-running jobs, pass wait_seconds (up to 900) to wait quietly inside Host control until the job finishes (attaching stdout/stderr tails immediately on exit) or the window elapses instead of tight-polling.',
             'inputSchema': schema({'id': S, 'job_id': S, 'action': {'type': 'string', 'enum': ['status', 'logs', 'stop']}, 'paths': A, 'wait_seconds': I}, ['id', 'job_id', 'action'])},
            {'name': 'resources', 'description': 'Inspect live assigned resources, search registered model/data assets (short case-insensitive substring query), prepare read-only execution paths, inspect references, or request a larger budget. Omit id for normal calls; reuse an id only to recover the exact same request, never for a different action or query. execution_access describes direct reuse or host staging: an asset on another local host is not automatically unusable. No training or allocation is implied.',
             'inputSchema': schema({'id': {'type': 'string', 'description': 'Optional request identity. Omit for a new request; reuse only with identical arguments.'},
                                    'action': {'type': 'string', 'enum': ['status', 'list', 'search', 'prepare', 'references', 'request_budget']},
                                    'query': S, 'asset_id': S, 'host': S, 'reason': S, 'resources': {'type': 'object'}}, ['action'])},
        ]

    def check_health(self, workspace, active_caps, requested_tool=None):
        needs = ('resources' in active_caps) if requested_tool is None else requested_tool == 'resources'
        if needs:
            service = read_json_or_empty(workspace / 'artifacts/resources/service.json')
            if service.get('status') != 'running' or time.time() - service.get('checked_epoch', 0) > 15:
                raise ValueError('The registered resource service is not running; start it before the research agent')

    def invoke(self, workspace, tool, args, deadline):
        if tool == 'resources' and not args.get('id'):
            args = {**args, 'id': uuid.uuid4().hex}
        kind = {'gpu_run': 'GPU', 'gpu_control': 'GPU_CONTROL', 'resources': 'RESOURCE'}[tool]
        wait_sec = 0.0
        if tool == 'gpu_control' and 'wait_seconds' in args:
            raw_wait = args.get('wait_seconds')
            if not isinstance(raw_wait, (int, float)) or isinstance(raw_wait, bool) or raw_wait < 0:
                raise ValueError('wait_seconds must be a non-negative number')
            wait_sec = min(float(raw_wait), 900.0)
            args = {**args, 'wait_seconds': int(wait_sec)} if wait_sec > 0 else {k: v for k, v in args.items() if k != 'wait_seconds'}
        rid = args.get('id')
        if not isinstance(rid, str) or not rid:
            raise ValueError('Use a stable request id and reuse it when polling/recovering')
        receipt = read_json_or_empty(workspace / 'control/support-receipts' / kind.lower() / (rid + '.json'))
        if receipt:
            return file_queue_request(
                workspace, kind, rid, args, deadline,
                terminal=(tool == 'resources' or (tool == 'gpu_control' and wait_sec > 0)),
            )
        if tool == 'gpu_control' and args.get('action') == 'status' and wait_sec > 0:
            # Skip waiting if the local GPU_RESPONSE already shows this job in a terminal state.
            target_job = args.get('job_id')
            gpu_resp = read_json_or_empty(workspace / 'GPU_RESPONSE.json')
            alloc_job = ((gpu_resp.get('result') or {}).get('allocation', {}).get('job_id')
                         if isinstance(gpu_resp.get('result'), dict) else None)
            if (gpu_resp
                    and (not target_job or gpu_resp.get('job_id') == target_job or alloc_job == target_job)
                    and gpu_resp.get('status') not in ('running', 'pending')):
                args = {k: v for k, v in args.items() if k != 'wait_seconds'}
                wait_sec = 0.0
        return file_queue_request(
            workspace, kind, rid, args, deadline,
            terminal=(tool == 'resources' or (tool == 'gpu_control' and wait_sec > 0)),
        )

    def host_services(self, workspace, settings, binding, host_source, active_caps):
        services = []
        if 'resources' in active_caps:
            registry = str(Path(settings['resource_registry']).resolve())
            services.append({
                'name': 'resources',
                'command': [
                    settings['resource_service_python'], '-B',
                    str(Path(host_source) / 'rsi-host'), 'resources',
                    '--workspace', str(workspace), '--registry', registry,
                ],
                'heartbeat': str(workspace / 'artifacts/resources/service.json'),
                'environment_file': settings.get('host_environment_file'),
                'binding': {
                    'path': str(workspace / 'control/RESOURCE_BINDING.json'),
                    'expected': {'registry_path': registry, 'deadline_epoch': binding['deadline_epoch']},
                },
            })
        ops = []
        if 'gpu_run' in active_caps:
            ops.append('gpu')
        if 'gpu_run' in active_caps or 'gpu_control' in active_caps:
            ops.append('gpu_control')
        if ops:
            services.append({'_merge_gpu_worker_ops': ops})
        return services
