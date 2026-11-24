"""Shared read-only cache plugin: cross-workspace >=64MiB artifact publishing & mounting."""
import json
from pathlib import Path
import subprocess

from rsi_agent.bridge import read_json, write_json
from rsi_agent.director_native import host_cli_command
from rsi_agent.plugins.plugin_api import ControllerPlugin


class SharedCachePlugin(ControllerPlugin):
    name = 'shared_cache'

    def extend_schema(self, role, schema):
        if role != 'director':
            string = {'type': 'string'}
            shared_artifact = {
                'type': 'object',
                'properties': {'name': string, 'path': string},
                'required': ['name', 'path'],
                'additionalProperties': False,
            }
            schema['properties']['shared_artifacts'] = {'type': 'array', 'items': shared_artifact}
            if 'shared_artifacts' not in schema['required']:
                schema['required'].append('shared_artifacts')

    def prompt_guidance(self, role, controller):
        if role == 'executor':
            return (
                '共享只读缓存（shared_cache / shared_artifacts）：`>=64 MiB` 的上游缓存默认以只读硬链接继承，'
                '如需覆盖写回同一文件名应先删再建或另存新名，避免复制整份缓存；若上下文给出 `shared_cache` 只读共享缓存目录，'
                '可复用的大特征目录（如 `work/cache/feats`）优先在 `RETURN.json` 的 `shared_artifacts` 中声明发布给后续任务零拷贝只读挂载。'
            )
        return None

    def on_build_executor_context(self, controller, tid, entry, work, context):
        shared_root = None if (work / 'control/SKILL_BINDING.json').is_file() else controller.shared_cache_root()
        if shared_root is None:
            return
        shared_root.mkdir(parents=True, exist_ok=True)
        shared_str = str(shared_root.resolve())
        (work / 'control').mkdir(parents=True, exist_ok=True)
        mounts_path = work / 'control/RESOURCE_MOUNTS.json'
        mounts = read_json(mounts_path) if mounts_path.is_file() else []
        if not any((m['source'] if isinstance(m, dict) else m) == shared_str for m in mounts):
            mounts.append(shared_str)
            write_json(mounts_path, mounts)
        manifests_dir = shared_root / '.manifests'
        available = ([read_json(p) for p in sorted(manifests_dir.glob('*.json'))]
                     if manifests_dir.is_dir() else [])
        context['shared_cache'] = {
            'path': shared_str,
            'available': available,
            'publish_field': 'RETURN.json -> shared_artifacts: [{"name": "...", "path": "relative/path"}]',
            'scope': 'Run-level read-only cache mounted across native and GPU workers; declare reusable >=64MiB feature dirs in RETURN.json shared_artifacts instead of duplicating per workspace.',
        }

    def on_finish_return(self, controller, tid, entry, result):
        if not (controller.config['backend'] == 'native'
                and result.get('status') == 'completed'
                and result.get('shared_artifacts')):
            return
        shared_root = controller.shared_cache_root()
        if shared_root is None:
            return
        from rsi_agent.director import _host_python
        try:
            evidence_dir = Path(entry.get('evidence') or controller.root / 'native' / tid) / 'publish-shared'
            evidence_dir.mkdir(parents=True, exist_ok=True)
            req_path = evidence_dir / 'PUBLISH_SHARED.json'
            write_json(req_path, {
                'workspace': entry['workspace'],
                'shared_root': str(shared_root),
                'task_id': tid,
                'items': result['shared_artifacts'],
                'evidence': str(evidence_dir),
            })
            proc = subprocess.run(
                host_cli_command(controller.config['native']['host_source'], 'publish-shared',
                                 '--request', str(req_path), host_python=_host_python(controller.config)),
                capture_output=True, text=True, check=False,
            )
            if proc.returncode == 0:
                result['published_shared_artifacts'] = json.loads(proc.stdout)
            else:
                err_file = evidence_dir / 'ERROR.json'
                detail = (read_json(err_file).get('reason') if err_file.is_file()
                          else (proc.stderr or proc.stdout).strip())
                result['shared_artifact_error'] = detail or f'publish-shared exit {proc.returncode}'
        except (OSError, ValueError, TypeError) as error:
            result['shared_artifact_error'] = str(error)
