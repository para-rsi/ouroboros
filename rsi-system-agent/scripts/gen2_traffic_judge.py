"""Run the sealed Traffic judge with all new outputs in Host-owned scratch."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile

from gen2_harness.contracts import verify_delivery
from gen2_harness.gates import ValidationLock, require
from gen2_harness.sandbox import intersects

# Invoke the sealed functions with external scratch. Their CLI path guards reserve official
# case runs for the judge, so neither the precheck nor this adapter writes into that tree.
DRIVER = '''
from pathlib import Path
import json, sys

import pandas as pd
from delivery_validate import receipts, validate
from replay_common import FIXTURES, PRIVATE, QUEUE_KEYS, prediction_keys, sandbox
from replay_execute import run_odme, run_queue, run_state
from score_dev import score
from seal_case import verify

candidate, out = map(Path, sys.argv[1:3])
mode, inventory = sys.argv[3:5]
lock = verify(inventory == 'full')
if mode == 'probe':
    _, prior_queue, _ = receipts(PRIVATE / 'runs/T0')
    window = next(row for row in json.loads((FIXTURES / 'queue_windows.json').read_text())
                  if row['split'] == 'validation')
    base = FIXTURES / 'queue' / window['window_id']
    keys = pd.read_csv(base / 'full/keys.csv', dtype=str)
    predictions = []
    for view in ('full', 'cut'):
        output = sandbox(candidate, base / view, out / view, 'queue', 'queue.csv', 1, out / (view + '.log'),
                         history=FIXTURES / 'queue_history')
        predictions.append(prediction_keys(pd.read_csv(output, dtype=str), keys, QUEUE_KEYS, ['queue_pred'], view))
    if not predictions[0].queue_pred.equals(predictions[1].queue_pred):
        raise ValueError('sealed queue probe failed prefix invariance')
    receipt = {'queue_cells_checked': len(keys), 'queue_prefix_invariant': True,
               'official_rows': lock['official_delivery']['rows'], 't0_receipt_windows': prior_queue['windows']}
elif mode == 'final':
    run_state(candidate, out, threads=4, workers=2)
    run_queue(candidate, out, workers=8)
    run_odme(candidate, out, threads=4)
    validate(out, submission=None)
    score(out, out / 'SCORE.json', workers=3)
    delivery = json.loads((out / 'DELIVERY.json').read_text())
    receipt = {'delivery_valid': delivery['valid'], 'official_rows': delivery['rows'],
               'queue_prefix_invariant': delivery['task2_prefix_invariance']['post_T_changed_cells'] == 0,
               'score': json.loads((out / 'SCORE.json').read_text())['S_state']}
else:
    raise ValueError('unknown judge mode')
(out / 'GEN2_JUDGE.json').write_text(json.dumps(receipt, allow_nan=False))
'''


@dataclass(frozen=True)
class TrafficJudge:
    lock: ValidationLock
    full_lock: bool = False

    def run(self, candidate, identity, mode, host_root):
        require(self.lock.entry == 'grader/score_dev.py' and identity['kind'] == 'directory' and
                identity['entry'] == 'replay.py', 'Traffic judge requires the sealed replay entry')
        require(not intersects(host_root, self.lock.root), 'Traffic judge outputs require external Host scratch')
        verify_delivery(candidate, identity)
        with tempfile.TemporaryDirectory(prefix='traffic-judge-', dir=host_root) as folder:
            output = Path(folder)
            interpreter = self.lock.root / 'grader/replay-python'
            subprocess.run([str(interpreter), '-B', '-c', DRIVER, str(candidate), str(output), mode,
                            'full' if self.full_lock else 'quick'],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=output,
                           env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'HOME': folder})
            receipt = json.loads((output / 'GEN2_JUDGE.json').read_bytes())
        require(receipt['queue_prefix_invariant'] is True and (mode != 'final' or receipt['delivery_valid'] is True),
                'sealed Traffic judge did not accept the replay')
        return {**receipt, 'source': 'sealed-judge', 'verified': True, 'lock': self.lock.version, 'entry': self.lock.entry,
                'identity': identity, 'mode': mode}
