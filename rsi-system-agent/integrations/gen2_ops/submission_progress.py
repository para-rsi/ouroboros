"""Persist the result of each platform operation before starting the next one."""
from ._host import read_object, write_object


class SubmissionProgress:
    def __init__(self, path, binding):
        self.path = path
        self.state = read_object(path, 'submission progress') if path.is_file() else {}
        original = self.state.get('binding')
        if original and original != binding:
            raise ValueError('cannot change the final upload binding across sends')
        self.state['binding'] = binding

    def _save(self):
        write_object(self.path, self.state)

    def phase(self, name, platform, request, action, validate, *, before=None):
        if name in self.state:
            return self.state[name]
        if self.state.get('pending') == name:
            reconcile = getattr(platform, 'reconcile', None)
            confirmation = reconcile(request['send_id'], name, dict(request)) if callable(reconcile) else None
            status = confirmation.get('status') if isinstance(confirmation, dict) else None
            if status == 'confirmed':
                return self._complete(name, validate(confirmation.get('result')))
            if status != 'absent':
                raise ValueError(f'Platform has not resolved the pending {name} operation')
            # Absence is authoritative for this exact account and send. A caller can
            # retry with the same account, or explicitly release the unused binding.
            self.state.pop('pending')
            self._save()
        if before is not None:
            before()
        self.state['pending'] = name
        self._save()
        return self._complete(name, validate(action()))

    def _complete(self, name, result):
        self.state[name] = result
        self.state.pop('pending')
        self._save()
        return result

    def release(self, platform, request):
        pending = self.state.get('pending')
        if not pending or any(key in self.state for key in ('pushed_version', 'quota_consumed', 'platform_submission_id')):
            raise ValueError('Only an unconfirmed first platform operation can release its upload binding')
        reconcile = getattr(platform, 'reconcile', None)
        result = reconcile(request['send_id'], pending, dict(request)) if callable(reconcile) else None
        if not isinstance(result, dict) or result.get('status') != 'absent':
            raise ValueError('Platform has not confirmed that the upload had no effect')
        self.state.clear()
        self._save()
