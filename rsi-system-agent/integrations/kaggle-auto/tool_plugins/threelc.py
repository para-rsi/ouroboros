"""3LC data-centric ML operation MCP tool plugin."""
from rsi_agent.tool_plugins.base import I, S, ToolPlugin, file_queue_request, schema


class ThreeLCToolPlugin(ToolPlugin):
    name = 'threelc'

    def tool_schemas(self):
        return [
            {'name': '3lc_run', 'description': 'Run/poll a bounded official 3LC plugin operation (import, train, predict) via the Host service. Reuse id only for identical arguments.',
             'inputSchema': schema({'id': S, 'operation': {'type': 'string', 'enum': ['import', 'train', 'predict']},
                                    'data_id': S, 'edits_file': S, 'train_id': S, 'mib': I, 'seconds': I,
                                    'conf': {'type': 'number'}, 'parameters': {'type': 'object'}}, ['id', 'operation'])},
            {'name': '3lc_control', 'description': 'Inspect logs/status or stop an owned 3LC job.',
             'inputSchema': schema({'id': S, 'request_id': S, 'operation': {'type': 'string', 'enum': ['status', 'stop']}}, ['id', 'request_id', 'operation'])},
        ]

    def invoke(self, workspace, tool, args, deadline):
        kind = {'3lc_run': 'THREELC', '3lc_control': 'THREELC_CONTROL'}[tool]
        rid = args.get('id')
        if not isinstance(rid, str) or not rid:
            raise ValueError('Use a stable request id and reuse it when polling/recovering')
        return file_queue_request(workspace, kind, rid, args, deadline, terminal=False)

    def host_services(self, workspace, settings, binding, host_source, active_caps):
        ops = []
        if '3lc_run' in active_caps:
            ops.append('threelc')
        if '3lc_run' in active_caps or '3lc_control' in active_caps:
            ops.append('threelc_control')
        return [{'_merge_gpu_worker_ops': ops}] if ops else []
