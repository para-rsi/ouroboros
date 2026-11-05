"""Public-only baseline ledger, following kaggle-auto's submission-ID boundary."""
import argparse
import json
import math
from pathlib import Path

from rsi_ml.io import save


def submission_view(row):
    status = str(row.get('status', 'UNKNOWN')).rsplit('.', 1)[-1]
    try:
        score = float(row.get('public_score'))
        if not math.isfinite(score):
            score = None
    except (ValueError, TypeError):
        score = None
    error = row.get('error_description') or ''
    stage = ('failed' if error or status in ('ERROR', 'FAILED') else
             'scored' if status == 'COMPLETE' and score is not None else 'awaiting_score')
    return {'ref': row.get('ref'), 'status': status, 'public_score': score,
            'error_description': error, 'description': row.get('description'), 'stage': stage}


def summarize(records):
    result = {'competitions': {}, 'total_submissions': 0, 'scored_competitions': 0}
    for record in records:
        slug, direction = record['competition'], record['direction']
        if slug in result['competitions']:
            raise ValueError(f'Duplicate competition: {slug}')
        if direction not in ('higher', 'lower'):
            raise ValueError(f'Unknown direction for {slug}')
        rows = [submission_view(row) for row in record['submissions']]
        scored = [r for r in rows if r['stage'] == 'scored']
        best = sorted(scored, key=lambda r: r['public_score'], reverse=direction == 'higher')[:1]
        result['competitions'][slug] = {'direction': direction, 'submissions': rows,
            'submission_count': len(rows), 'best': best[0] if best else None,
            'checked_at': record.get('read_at'), 'baseline_round_verified': False,
            'baseline_note': 'A score alone does not verify source reading, research or execution conditions.'}
        result['total_submissions'] += len(rows)
        result['scored_competitions'] += bool(best)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--readback', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    value = summarize(json.loads(args.readback.read_text()))
    save(args.output, value)
    print(json.dumps({k: v for k, v in value.items() if k != 'competitions'}))


if __name__ == '__main__':
    main()
