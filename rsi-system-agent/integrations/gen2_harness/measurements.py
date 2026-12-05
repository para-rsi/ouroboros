"""Aggregate repeated evidence for the same frozen candidate."""
from dataclasses import replace

from .contracts import Evidence


def conservative_evidence(history, latest, parent, evaluator, direction):
    samples = [Evidence(**row.get('measurement', row['Evidence'])) for row in history]
    valid = [sample for sample in (*samples, latest) if not sample.invalid]
    if not valid:
        return latest

    scores = {}
    for key in ('target', 'proxy'):
        values = [getattr(sample, key) for sample in valid if getattr(sample, key) is not None]
        scores[key] = min(values, key=lambda score: direction * score) if values else None
    aggregate = replace(valid[-1], **scores, interval=None, exact=False, ruler=None, parent_sha256=None)
    ruler = next((key for key in scores if scores[key] is not None and parent['Evidence'][key] is not None), None)
    if ruler is None:
        return aggregate
    label = getattr(evaluator, ruler + '_ruler')
    intervals = []
    paired = False
    for sample in valid:
        score = getattr(sample, ruler)
        if score is None:
            continue
        gain = direction * (score - parent['Evidence'][ruler])
        if sample.ruler == label and (sample.interval or sample.exact):
            intervals.append(sample.interval or (gain, gain))
            paired = True
        intervals.append((gain, gain))
    if not paired:
        return aggregate
    low = min(interval[0] for interval in intervals)
    high = max(interval[1] for interval in intervals)
    return replace(aggregate, ruler=label, interval=(low, high), parent_sha256=parent['Artifact']['sha256'])
