"""Online tools that cross the sandbox boundary through Host-approved operations."""
from pathlib import Path
import time

from .presets import current_host

OPS_FIELDS = {
    'install_packages': ({'packages'}, {'packages'}),
    'search_assets': (set(), {'query', 'modality', 'kind', 'host', 'limit'}),
    'request_help': ({'reason'}, {'reason', 'unblock_steps', 'line_id', 'evidence_refs'}),
    'submit_candidate': ({'candidate_id', 'submission_kind'}, {'candidate_id', 'submission_kind'}),
}


class OnlineOps:
    def __init__(self, server, *, platform=None):
        self.server, self.platform = server, platform
        self.restart_at = None
        self.enabled = server.host.ops.online_tools

    def dispatch(self, name, data):
        with self.server.host.evaluation_lock:
            if not self.server.execution_id or self.server.turn_end <= time.monotonic():
                return {'status': 'no_active_session'}
            if self.restart_at is not None and name in ('install_packages', 'request_help'):
                return {'status': 'restart_pending'}
            return getattr(self, name)(**data)

    def install_packages(self, packages):
        host = self.server.host
        available = min(self.server.turn_end - time.monotonic(), host.remaining() - self.server.reserve)
        if available <= 2:
            return {'status': 'budget_exhausted'}
        before = host.ops.python_env
        receipt = host.ops.freeze_env(packages, network=host.ops.install_online, timeout=available - 2)
        restart = before != host.ops.python_env
        if restart:
            self.restart_at = time.monotonic() + 1
        return dict(status='installed', requested=receipt['install']['requirements'], packages={
            name: receipt['packages'].get(name) for name in receipt['install']['requirements']},
            environment=f'venv-v{receipt.get("version", 1)}', restart=restart, python='/python-env/bin/python')

    def search_assets(self, **filters):
        box = getattr(self.server.adapter, 'box', None)
        mounts = box.mounts if box is not None else {}
        result = self.server.host.ops.search_assets(**filters)
        local = current_host()
        for row in result['results']:
            location = row['host_paths'].get(local)
            path = Path(location).resolve() if location else None
            available = path is not None and path.exists()
            mounted = next((str(Path('/') / key / path.relative_to(source)) for key, source in mounts.items()
                            if available and path.is_relative_to(source)), None)
            row.update(current_host=local, available_on_current_host=available,
                       mounted=mounted is not None, sandbox_path=mounted)
        return result

    def request_help(self, **request):
        result = self.server.host.ops.request_help(**request)
        if not self.server.host.ops.help.check_unblock(result['request_id'])['can_resume']:
            self.restart_at = time.monotonic() + 1
        return {**result, 'status': 'paused' if self.restart_at is not None else 'resolved'}

    def submit_candidate(self, candidate_id, submission_kind):
        ops = self.server.host.ops
        ops.stage_submission(candidate_id, submission_kind=submission_kind)
        if self.platform is None:
            return {'status': 'queued', 'candidate_id': candidate_id, 'submission_kind': submission_kind}
        return ops.submit(candidate_id, self.platform, submission_kind=submission_kind)
