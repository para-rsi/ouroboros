"""MID staging and public feedback readback MCP tool plugin."""
import re

from rsi_agent.tool_plugins.base import A, S, ToolPlugin, read_json_or_empty, schema, write_json_atomic


class MidFeedbackToolPlugin(ToolPlugin):
    name = 'mid_feedback'

    def tool_schemas(self):
        return [
            {'name': 'stage_mid', 'description': 'Stage an immutable MID manifest only if the task has an authorized slot. It does not submit or add budget.',
             'inputSchema': schema({'candidate': S, 'bundle_dir': S, 'submission_csv': S, 'replay_argv': A,
                                    'replay_gpu_mib': {'type': 'integer'}, 'development_evidence': A, 'source_references': A},
                                   ['candidate', 'bundle_dir', 'submission_csv', 'replay_argv', 'development_evidence', 'source_references'])},
            {'name': 'mid_status', 'description': 'Read this workspace own MID feedback. Missing/pending is not a score.',
             'inputSchema': schema({})},
        ]

    def invoke(self, workspace, tool, args, deadline):
        if tool == 'mid_status':
            fb = read_json_or_empty(workspace / 'MID_FEEDBACK.json')
            if fb:
                return fb
            max_mid = int(read_json_or_empty(workspace / 'control/JOB.json').get('max_mid', 0) or 0)
            return {'status': 'not_requested_or_pending', 'max_mid': max_mid}
        job = read_json_or_empty(workspace / 'control/JOB.json')
        max_mid = int(job.get('max_mid', 0) or 0)
        if max_mid < 1:
            raise ValueError('This registered task has no MID submission slot')
        cand = args.get('candidate')
        if not isinstance(cand, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', cand):
            raise ValueError('Use a short candidate identifier for stage_mid')
        req_dir = workspace / 'control' / 'mid-requests'
        cand_path = req_dir / (cand + '.json')
        old_cand = read_json_or_empty(cand_path)
        if old_cand and old_cand != args:
            raise ValueError('MID is already staged; preserve it and its receipt')
        existing = sorted(req_dir.glob('*.json')) if req_dir.is_dir() else []
        legacy = workspace / 'MID.json'
        old_legacy = read_json_or_empty(legacy)
        if max_mid == 1 and old_legacy and old_legacy != args:
            raise ValueError('MID is already staged; preserve it and its receipt')
        if not old_cand and len(existing) >= max_mid:
            raise ValueError('MID is already staged; preserve it and its receipt')
        if not old_cand:
            write_json_atomic(cand_path, args)
        if not old_legacy:
            write_json_atomic(legacy, args)
        staged_count = len(existing) + (0 if old_cand else 1)
        return {'status': 'staged', 'candidate': cand, 'staged_count': staged_count, 'max_mid': max_mid,
                'note': 'Host must replay/validate/publish. This is not a platform receipt.'}
