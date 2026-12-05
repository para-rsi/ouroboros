"""Aggregate repeated evidence for the same frozen candidate."""
from dataclasses import replace
from math import isfinite

from .contracts import Evidence
from .gates import require


def check_evidence(evidence, parent, evaluator):
    require(isinstance(evidence, Evidence) and isinstance(evidence.exact, bool) and
            all(isfinite(s) for s in (evidence.target, evidence.proxy)
                if s is not None) and (evidence.invalid or evidence.target is not None or evidence.proxy is not None),
            'evaluator returned invalid evidence')
    if evidence.invalid:
        return Evidence(invalid=evidence.invalid, diagnostic=evidence.diagnostic)
    if evidence.interval is not None or evidence.exact:
        ruler_scores = {evaluator.target_ruler: evidence.target, evaluator.proxy_ruler: evidence.proxy}
        require(parent and evidence.parent_sha256 == parent['Artifact']['sha256'] and
                ruler_scores.get(evidence.ruler) is not None and not (evidence.interval is not None and evidence.exact),
                'paired evidence requires its ruler and frozen parent')
    if evidence.interval is not None:
        low, high = evidence.interval
        require(isfinite(low) and isfinite(high) and low <= high, 'invalid paired interval')
    return evidence


def verdict(evidence, parent, line, evaluator, direction, min_effect):
    if evidence.invalid or not parent:
        return ('invalid' if evidence.invalid else 'inconclusive'), None, None, None, None
    scores = {key: direction * (value - parent['Evidence'][key])
              for key, value in (('target', evidence.target), ('proxy', evidence.proxy))
              if value is not None and parent['Evidence'][key] is not None}
    ruler = next((key for key in scores if evidence.ruler == getattr(evaluator, key + '_ruler')), next(iter(scores), None))
    gain = scores.get(ruler)
    status, attribution = 'inconclusive', None
    if ruler and evidence.ruler == getattr(evaluator, ruler + '_ruler') and (evidence.interval is not None or evidence.exact):
        low, high = evidence.interval or (gain, gain)
        status = 'promising' if low >= min_effect else 'refuted' if high < min_effect else status
    if ruler == 'target' and line['origin'] == 'public':
        attribution = {'public_absorption_delta': gain, 'source': line['source']}
    if ruler == 'target' and line['ablation']:
        attribution = {'internal_ablation_delta': gain, 'matched_parent_sha256': parent['Artifact']['sha256']}
    return status, ruler, gain, (scores['proxy'], scores['target']) if len(scores) == 2 else None, attribution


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
    rulers = [key for key in scores if scores[key] is not None and parent['Evidence'][key] is not None]
    ruler = next((key for key in rulers if any(sample.ruler == getattr(evaluator, key + '_ruler') for sample in valid)),
                 None)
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
