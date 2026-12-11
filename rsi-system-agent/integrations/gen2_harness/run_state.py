"""Resume the same run clock and native session after a Host process exits."""
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from integrations.gen2_ops._host import read_object, write_object

from .gates import Deadline, require


class RunState:
    def __init__(self, root, data):
        self.path = Path(root) / 'host/RUN_STATE.json'
        self.data = data

    @classmethod
    def start(cls, root, deadline, *, started_at, budget_seconds, driver):
        state = cls(root, dict(schema_version=1, run_id=uuid4().hex, started_at=started_at, budget_seconds=budget_seconds,
                               run_deadline=deadline.run_end, deadline=asdict(deadline), driver=driver,
                               session_id=None, private_state=None, best_candidate_id=None, workspace_base=None,
                               requested_packages=[], packages_network=False))
        state.path.parent.mkdir(mode=0o700, exist_ok=True)
        state.update()
        return state

    @classmethod
    def load(cls, root):
        state = cls(root, read_object(Path(root) / 'host/RUN_STATE.json', 'run state'))
        require(state.data.get('schema_version') == 1 and state.data.get('run_deadline') == state.deadline.run_end,
                'Invalid persisted run clock')
        return state

    @property
    def deadline(self):
        return Deadline(**self.data['deadline'])

    def update(self, **changes):
        self.data = {**self.data, **changes}
        write_object(self.path, self.data)

    def track_session(self, session_id, *, engine, private_state, slot_id):
        if session_id:
            self.update(session_id=session_id, engine=engine, private_state=private_state, session_slot=slot_id)

    def session(self, session_id):
        if session_id and session_id == self.data['session_id']:
            return dict(session_id=session_id, engine=self.data['engine'], private_state=self.data['private_state'],
                        slot_id=self.data.get('session_slot'), workspace=self.data.get('workspace'),
                        online_tools=self.data.get('online_tools', False))

    def clear_session(self):
        self.update(session_id=None, private_state=None)
