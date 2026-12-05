"""Shared checks for non-negative, finite numeric predictions."""
from math import isfinite, isinf, isnan


def check_finite_predictions(predictions, columns, *, expected_rows):
    issues = []
    for column in columns:
        if column not in predictions:
            issues.append(f'{column}: missing column ({expected_rows} expected values)')
            continue
        missing = infinite = negative = nonnumeric = 0
        for value in predictions[column]:
            try:
                number = float('nan') if value is None else float(value)
            except (TypeError, ValueError, OverflowError):
                nonnumeric += 1
                continue
            missing += isnan(number)
            infinite += isinf(number)
            negative += isfinite(number) and number < 0
        if missing or infinite or negative or nonnumeric:
            issues.append(f'{column}: NaN={missing}, Inf={infinite}, negative={negative}, nonnumeric={nonnumeric}')
    if issues:
        raise ValueError(' | '.join(issues))
