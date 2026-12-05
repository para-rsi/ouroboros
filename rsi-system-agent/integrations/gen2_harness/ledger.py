"""Host-only append log, paired ruler calibration and live counters."""
import fcntl
import json
import logging
import os
from pathlib import Path

LOG = logging.getLogger(__name__)


def write_json(path: Path, value) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def append(path: Path, event: dict) -> None:
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def read_events(path: Path) -> list[dict]:
    events = []
    if not path.exists():
        return events
    with path.open('r+b') as stream:
        while raw := stream.readline():
            if not raw.endswith(b'\n'):
                stream.truncate(stream.tell() - len(raw))
                os.fsync(stream.fileno())
                LOG.warning('Discarded %d bytes from an incomplete ledger entry in %s', len(raw), path)
                break
            events.append(json.loads(raw))
    return events


class Ledger:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.ownership = (root / 'host.lock').open('a')
        try:
            fcntl.flock(self.ownership, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.path = root / 'LEDGER.jsonl'
            self.events = read_events(self.path)
            self.publish()
        except BaseException:
            self.ownership.close()
            raise

    def log(self, kind: str, **fields) -> None:
        event = {'kind': kind, **fields}
        append(self.path, event)
        self.events.append(event)
        if kind in {'evaluate', 'tool', 'explore', 'line', 'final', 'submission'}:
            self.publish()

    def of(self, kind: str) -> list[dict]:
        return [event for event in self.events if event['kind'] == kind]

    def publish(self) -> None:
        write_json(self.root / 'CANARIES.json', self.canaries())

    def selection_accounting(self, primary, direction, *, require_probe=False):
        accepted = {event['candidate_id'] for event in self.of('judge')
                    if event['mode'] == 'probe' and event['status'] == 'ok'}
        ruler, selected = primary['ruler'], primary['public_score']
        scores = ((event['Candidate']['id'], event['Evidence'][ruler]) for event in self.of('evaluate')
                  if event['status'] != 'invalid' and event['Evidence'][ruler] is not None
                  and (not require_probe or event['Candidate']['id'] in accepted))
        best_id, best_score = max(scores, key=lambda item: direction * item[1])
        return dict(best_seen_candidate=best_id, best_seen_score=best_score, selected_primary=primary['ref'],
                    selected_primary_score=selected, selection_loss=direction * (best_score - selected))

    def canaries(self) -> dict:
        evaluations = self.of('evaluate')
        attempts = evaluations + self.of('tool')
        failures = sum(event.get('status') == 'invalid' or bool((event.get('measurement') or {}).get('invalid'))
                       for event in attempts)
        opportunities = {ref for event in self.of('line') + self.of('explore') for ref in event['opportunities']}
        verified = [event for event in evaluations if event['status'] != 'invalid']
        submissions = {event['candidate_id'] for event in self.of('submission')}
        validated = {ref for event in verified for ref in event['opportunities']}
        selected = {ref for event in verified if event['Candidate']['id'] in submissions
                    for ref in event['opportunities']}
        return {'research_conversion': {'validated': len(validated & opportunities),
                                        'submitted': len(selected & opportunities), 'opportunities': len(opportunities),
                                        'validation_rate': len(validated & opportunities) / len(opportunities) if opportunities else None,
                                        'submission_rate': len(selected & opportunities) / len(opportunities) if opportunities else None},
                'harness_friction': {'failures': failures, 'attempts': len(attempts),
                                     'rate': failures / len(attempts) if attempts else None}}

    def calibration(self, parent: str, records: dict) -> dict:
        def parent_identity(record):
            return record['Artifact']['sha256'], record['Candidate']['entry']

        def sign(value):
            return (value > 0) - (value < 0)

        identity = parent_identity(records[parent])
        pairs = {}
        for event in records.values():
            parent_id, deltas = event['Candidate']['parent'], event['paired_deltas']
            if parent_id and deltas is not None and parent_identity(records[parent_id]) == identity:
                directions = tuple(map(sign, deltas))
                if any(directions):
                    pairs.setdefault(event['Artifact']['fingerprint'], directions)

        count = len(pairs)
        agreement = sum(a == b for a, b in pairs.values()) / count if count else None
        warning = count >= 8 and agreement < 0.70
        return {'pairs': count, 'agreement': agreement, 'warning': warning,
                'status': 'calibrated' if count >= 8 and not warning else 'uncalibrated'}
