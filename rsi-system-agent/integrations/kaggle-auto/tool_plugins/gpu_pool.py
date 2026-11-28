"""GPU pool & resource discovery MCP tool plugin (includes gpu_control wait_seconds & fatal fast-fail)."""
from pathlib import Path
import re
import time
import uuid

from rsi_agent.tool_plugins.base import (
    A, I, S, ToolPlugin, file_queue_request, read_json_or_empty, schema,
)

FATAL_GPU_CONTROL_PATTERNS = (
    re.compile(r"can't open file .*(?:gpu52_job|namespace)\.py.*No such file or directory", re.I),
    re.compile(r"Shared workspace must reside under", re.I),
    re.compile(r"/opt/rsi/python(?:/bin/python)?:.*Not a directory", re.I),
)


def detect_fatal_gpu_control_error(response):
    """Return matched fatal infra error reason if remote GPU control failed deterministically."""
    if not isinstance(response, dict):
        return None
    parts = [
        response.get('error'),
        response.get('reason'),
        response.get('stderr'),
    ]
    res = response.get('result')
    if isinstance(res, dict):
        parts.extend([res.get('error'), res.get('reason'), res.get('stderr'), res.get('message')])
    blob = ' | '.join(str(p) for p in parts if p)
    if not blob:
        return None
    for pat in FATAL_GPU_CONTROL_PATTERNS:
        if pat.search(blob):
            return blob[:240]
    return None


class GpuPoolToolPlugin(ToolPlugin):
    name = 'gpu_pool'

    def __init__(self):
        self._control_error_streaks = {}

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
        resp = file_queue_request(
            workspace, kind, rid, args, deadline,
            terminal=(tool == 'resources' or (tool == 'gpu_control' and wait_sec > 0)),
        )
        if tool == 'gpu_control' and isinstance(resp, dict):
            resp = self._annotate_fatal_control_error(workspace, args.get('job_id') or rid, resp)
        return resp

    def _annotate_fatal_control_error(self, workspace, job_key, resp):
        key = (str(workspace), str(job_key))
        fatal_msg = detect_fatal_gpu_control_error(resp)
        if fatal_msg:
            self._control_error_streaks.pop(key, None)
            return {
                **resp,
                'status': 'failed',
                'terminal': True,
                'infra_fatal': True,
                'infra_fatal_reason': fatal_msg,
            }
        res = resp.get('result') if isinstance(resp.get('result'), dict) else {}
        is_ctrl_err = (resp.get('ok') is False or res.get('ok') is False) and resp.get('status') not in ('completed', 'failed', 'stopped')
        if is_ctrl_err:
            err_sig = str(resp.get('error') or res.get('error') or resp.get('reason') or 'unknown')[:160]
            prev_sig, prev_cnt = self._control_error_streaks.get(key, ('', 0))
            cnt = prev_cnt + 1 if err_sig == prev_sig else 1
            self._control_error_streaks[key] = (err_sig, cnt)
            if cnt >= 3:
                return {
                    **resp,
                    'status': 'failed',
                    'terminal': True,
                    'infra_fatal': True,
                    'infra_fatal_reason': f'Repeated identical GPU control error ({cnt}x): {err_sig}',
                }
        else:
            self._control_error_streaks.pop(key, None)
        return resp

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
