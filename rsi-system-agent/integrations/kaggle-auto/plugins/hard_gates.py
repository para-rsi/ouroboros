"""Pure Objective Diagnostic Signals ControllerPlugin.

Computes lightweight, non-blocking diagnostic telemetry for Director & U without
overriding Director's autonomy or auto-stopping/rejecting research lines:
  1. Consecutive [NO-OP] streak tracking: flags repeated byte-identical candidate
     registrations as an advisory signal (never sets stop_requested or blocks dispatch).
  2. CV vs Public LB pairwise concordance (`protocol_validity`): pairs only file-exact
     (file_match is not False) candidates and returns `insufficient` below 3 pairs.
  3. OOF vs Test distribution parity check: reports FAIL only on deterministic
     integrity failures (NaN/Inf or single-value/single-class collapse), WARN on
     valid distribution shifts, and SKIPPED for non-CSV bundles.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path
import random
import re
import zipfile

from rsi_agent.plugins.plugin_api import ControllerPlugin

_MAX_PARITY_CSV_BYTES = 25 * 1024 * 1024
_ID_COL_NAMES = frozenset({'id', 'row_id', 'index', 'sample_id', 'uid', 'key'})
_META_COL_NAMES = frozenset({
    'fold', 'fold_id', 'subject', 'subject_id', 'group', 'group_id',
    'file', 'filename', 'recording', 'run', 'run_num', 'split', 'trial',
    'y_true', 'label', 'target_true', 'true', 'ground_truth', 'actual',
})


def _try_float(val: str) -> float | None:
    try:
        x = float(val)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _parse_csv_stream(text_stream) -> tuple[str, list[float] | None, list[str], int] | None:
    reader = csv.reader(text_stream)
    header = next(reader, None)
    if not header:
        return None
    cols = [c.strip() for c in header]
    # Pick prediction column: prefer explicit pred/prob/score/target, else last non-ID/non-meta col.
    pred_idx = None
    preferred = ('pred', 'prediction', 'prob', 'proba', 'p_move', 'score', 'logit', 'target', 'y_pred')
    for idx, name in enumerate(cols):
        low = name.lower()
        if any(low == p or low.startswith(p + '_') or low.endswith('_' + p) for p in preferred):
            pred_idx = idx
            break
    if pred_idx is None:
        for idx in range(len(cols) - 1, -1, -1):
            low = cols[idx].lower()
            if low not in _ID_COL_NAMES and low not in _META_COL_NAMES:
                pred_idx = idx
                break
    if pred_idx is None:
        pred_idx = len(cols) - 1
    raw_vals: list[str] = []
    nums: list[float] = []
    nonfinite = 0
    all_numeric = True
    for row in reader:
        if not row or pred_idx >= len(row):
            continue
        v = row[pred_idx].strip()
        raw_vals.append(v)
        if not v or v.lower() in ('nan', 'inf', '-inf', '+inf', 'none', 'null'):
            nonfinite += 1
            continue
        fv = _try_float(v)
        if fv is None:
            all_numeric = False
        else:
            nums.append(fv)
    if not raw_vals:
        return None
    return cols[pred_idx], (nums if all_numeric and nums else None), raw_vals, nonfinite


def _read_csv_prediction_series(path: Path) -> tuple[str, list[float] | None, list[str], int, str] | None:
    """Extract primary prediction column + full SHA-256 from a CSV using stdlib only."""
    if not path.is_file() or path.suffix.lower() != '.csv':
        return None
    try:
        if path.stat().st_size == 0 or path.stat().st_size > _MAX_PARITY_CSV_BYTES:
            return None
        raw_bytes = path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        parsed = _parse_csv_stream(io.StringIO(raw_bytes.decode('utf-8', errors='replace'), newline=''))
        if parsed is None:
            return None
        return (*parsed, sha)
    except OSError:
        return None


def _read_csv_prediction_series_from_zip(
    zip_path: Path, submission_filename: str | None = None, *, member_name: str | None = None,
) -> tuple[tuple[str, list[float] | None, list[str], int, str], str] | None:
    """Extract prediction column, SHA-256, and exact member name from a CSV inside a delivery.zip."""
    if not zip_path.is_file() or zip_path.suffix.lower() != '.zip':
        return None
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            infos = [i for i in zf.infolist() if not i.is_dir() and i.filename.lower().endswith('.csv')]
            if not infos:
                return None
            chosen = None
            if member_name:
                target_norm = str(member_name).replace('\\', '/').lstrip('./')
                target_base = target_norm.rsplit('/', 1)[-1]
                for info in infos:
                    if info.filename.replace('\\', '/').lstrip('./') == target_norm:
                        chosen = info
                        break
                if chosen is None:
                    for info in infos:
                        if info.filename.rsplit('/', 1)[-1] == target_base:
                            chosen = info
                            break
            else:
                probe_names = [submission_filename] if submission_filename else ['submission.csv']
                for want in probe_names:
                    if not want or not str(want).lower().endswith('.csv'):
                        continue
                    for info in infos:
                        if info.filename == want or info.filename.rsplit('/', 1)[-1] == want:
                            chosen = info
                            break
                    if chosen is not None:
                        break
                if chosen is None and len(infos) == 1:
                    chosen = infos[0]
            if chosen is None or chosen.file_size == 0 or chosen.file_size > _MAX_PARITY_CSV_BYTES:
                return None
            raw_bytes = zf.read(chosen)
            sha = hashlib.sha256(raw_bytes).hexdigest()
            parsed = _parse_csv_stream(io.StringIO(raw_bytes.decode('utf-8', errors='replace'), newline=''))
            if parsed is None:
                return None
            return (*parsed, sha), chosen.filename
    except (OSError, zipfile.BadZipFile):
        return None


def compute_oof_test_parity(
    oof_path: str | Path | None,
    delivery_path: str | Path | None,
    *,
    submission_filename: str | None = None,
    zip_member: str | None = None,
) -> dict:
    """Deterministic stdlib OOF vs Test distribution parity check (records exact audited file/member & SHA-256)."""
    if not oof_path or not delivery_path:
        return {'status': 'SKIPPED', 'reason': 'missing_path'}
    p_oof = Path(oof_path)
    p_sub = Path(delivery_path)
    if p_oof.suffix.lower() != '.csv':
        return {'status': 'SKIPPED', 'reason': 'non_csv_oof'}
    sub_suf = p_sub.suffix.lower()
    audited_file: str | None = None
    audited_zip_member: str | None = None
    if sub_suf == '.csv':
        s_sub = _read_csv_prediction_series(p_sub)
        audited_file = p_sub.name
    elif sub_suf == '.zip':
        zip_res = _read_csv_prediction_series_from_zip(
            p_sub, submission_filename=submission_filename, member_name=zip_member,
        )
        if zip_res is None:
            return {'status': 'SKIPPED', 'reason': 'non_csv_delivery'}
        s_sub, audited_zip_member = zip_res
        audited_file = Path(audited_zip_member).name
    elif p_sub.is_dir():
        probe = submission_filename if (submission_filename and submission_filename.lower().endswith('.csv')) else 'submission.csv'
        target_csv = p_sub / probe
        s_sub = _read_csv_prediction_series(target_csv)
        audited_file = target_csv.name
        if s_sub is None:
            return {'status': 'SKIPPED', 'reason': 'non_csv_delivery'}
    else:
        return {'status': 'SKIPPED', 'reason': 'non_csv_delivery'}
    s_oof = _read_csv_prediction_series(p_oof)
    if s_oof is None or s_sub is None:
        return {'status': 'SKIPPED', 'reason': 'unreadable_or_oversize_csv'}

    oof_col, oof_nums, oof_raw, oof_bad, _ = s_oof
    sub_col, sub_nums, sub_raw, sub_bad, sub_sha = s_sub
    provenance = {
        'audited_file': audited_file,
        'audited_zip_member': audited_zip_member,
        'audited_sha256': sub_sha,
    }
    issues: list[str] = []
    status = 'OK'

    if oof_bad > 0 or sub_bad > 0:
        return {
            'status': 'FAIL', 'mode': 'nonfinite',
            'oof_col': oof_col, 'test_col': sub_col,
            'oof_nonfinite': oof_bad, 'test_nonfinite': sub_bad,
            'issues': [f'nonfinite predictions (oof={oof_bad}, test={sub_bad})'],
            **provenance,
        }

    # Case A: Both numeric (continuous scores/probs/regression)
    if oof_nums is not None and sub_nums is not None:
        uniq_sub = len(set(round(x, 8) for x in sub_nums))
        if uniq_sub <= 1 and len(sub_nums) >= 10:
            return {
                'status': 'FAIL', 'mode': 'numeric',
                'oof_col': oof_col, 'test_col': sub_col,
                'test_unique': uniq_sub,
                'issues': ['test predictions collapsed to a single constant value'],
                **provenance,
            }
        # If OOF is continuous probability in [0,1] and test is binary 0/1, compare positive rate.
        oof_in_01 = min(oof_nums) >= -1e-6 and max(oof_nums) <= 1.0 + 1e-6
        sub_bin = set(sub_nums) <= {0.0, 1.0}
        if oof_in_01 and sub_bin:
            oof_rate = sum(1 for x in oof_nums if x >= 0.5) / len(oof_nums)
            sub_rate = sum(1 for x in sub_nums if x >= 0.5) / len(sub_nums)
            diff = abs(oof_rate - sub_rate)
            if diff > 0.12:
                status = 'WARN'
                issues.append(f'pos_rate_shift={diff:.3f} (oof={oof_rate:.3f}, test={sub_rate:.3f})')
            return {
                'status': status, 'mode': 'prob_vs_binary',
                'oof_col': oof_col, 'test_col': sub_col,
                'oof_pos_rate': round(oof_rate, 4), 'test_pos_rate': round(sub_rate, 4),
                'issues': issues,
                **provenance,
            }

        oof_mean = sum(oof_nums) / len(oof_nums)
        sub_mean = sum(sub_nums) / len(sub_nums)
        oof_std = math.sqrt(sum((x - oof_mean) ** 2 for x in oof_nums) / max(1, len(oof_nums)))
        sub_std = math.sqrt(sum((x - sub_mean) ** 2 for x in sub_nums) / max(1, len(sub_nums)))
        std_ratio = (sub_std / oof_std) if oof_std > 1e-12 else 1.0
        mean_z = (abs(sub_mean - oof_mean) / oof_std) if oof_std > 1e-12 else 0.0
        if std_ratio < 0.5 or std_ratio > 2.0 or mean_z > 0.75:
            status = 'WARN'
            issues.append(f'numeric_shift(std_ratio={std_ratio:.2f}, mean_z={mean_z:.2f})')
        return {
            'status': status, 'mode': 'numeric',
            'oof_col': oof_col, 'test_col': sub_col,
            'oof_mean': round(oof_mean, 5), 'test_mean': round(sub_mean, 5),
            'std_ratio': round(std_ratio, 4), 'mean_z_shift': round(mean_z, 4),
            'issues': issues,
            **provenance,
        }

    # Case B: Categorical / binary labels (e.g. 'move'/'rest')
    uniq_sub_str = sorted(set(v.lower() for v in sub_raw))
    if len(uniq_sub_str) <= 1 and len(sub_raw) >= 10:
        return {
            'status': 'FAIL', 'mode': 'categorical',
            'oof_col': oof_col, 'test_col': sub_col,
            'test_classes': uniq_sub_str,
            'issues': [f'test predictions collapsed to single class: {uniq_sub_str}'],
            **provenance,
        }
    if len(uniq_sub_str) == 2:
        pos_lbl = uniq_sub_str[1]
        sub_rate = sum(1 for v in sub_raw if v.lower() == pos_lbl) / len(sub_raw)
        if oof_nums is not None and min(oof_nums) >= -1e-6 and max(oof_nums) <= 1.0 + 1e-6:
            oof_rate = sum(1 for x in oof_nums if x >= 0.5) / len(oof_nums)
        else:
            oof_rate = sum(1 for v in oof_raw if v.lower() == pos_lbl) / len(oof_raw)
        diff = abs(oof_rate - sub_rate)
        if diff > 0.12:
            status = 'WARN'
            issues.append(f'class_rate_shift={diff:.3f} (oof={oof_rate:.3f}, test={sub_rate:.3f})')
        return {
            'status': status, 'mode': 'categorical_binary',
            'oof_col': oof_col, 'test_col': sub_col,
            'oof_rate': round(oof_rate, 4), 'test_rate': round(sub_rate, 4),
            'issues': issues,
            **provenance,
        }
    return {
        'status': 'OK', 'mode': 'categorical_multi',
        'oof_col': oof_col, 'test_col': sub_col, 'issues': [],
        **provenance,
    }


_TRUTH_COL_NAMES = frozenset({'y_true', 'label', 'target_true', 'true', 'ground_truth', 'actual'})
_PROPORTION_METRIC_RE = re.compile(
    r'(?:^|[_-])(?:acc|accuracy|balanced_accuracy|error_rate|err_rate|hit_rate|top1|top_1|pass_rate|exact_match|em)(?:$|[_-])',
    re.I,
)


def _is_proportion_metric(metric_name: str | None) -> bool:
    return bool(metric_name and _PROPORTION_METRIC_RE.search(str(metric_name).strip()))


def _read_oof_table(path: Path) -> dict | None:
    """Read CSV prediction column (+ optional ID and ground-truth columns) with stdlib only."""
    if not path.is_file() or path.suffix.lower() != '.csv':
        return None
    try:
        st = path.stat()
        if st.st_size == 0 or st.st_size > _MAX_PARITY_CSV_BYTES:
            return None
        raw_bytes = path.read_bytes()
    except OSError:
        return None
    sha = hashlib.sha256(raw_bytes).hexdigest()
    reader = csv.reader(io.StringIO(raw_bytes.decode('utf-8', errors='replace'), newline=''))
    header = next(reader, None)
    if not header:
        return None
    cols = [c.strip() for c in header]
    lows = [c.lower() for c in cols]

    id_idx = next((i for i, c in enumerate(lows) if c in _ID_COL_NAMES), None)
    truth_idx = next((i for i, c in enumerate(lows) if c in _TRUTH_COL_NAMES), None)

    pred_idx = None
    preferred = ('pred', 'prediction', 'prob', 'proba', 'p_move', 'score', 'logit', 'target', 'y_pred')
    for idx, low in enumerate(lows):
        if idx == truth_idx or idx == id_idx:
            continue
        if any(low == p or low.startswith(p + '_') or low.endswith('_' + p) for p in preferred):
            pred_idx = idx
            break
    if pred_idx is None:
        for idx in range(len(lows) - 1, -1, -1):
            if idx != truth_idx and idx != id_idx and lows[idx] not in _META_COL_NAMES:
                pred_idx = idx
                break
    if pred_idx is None:
        return None

    ids: list[str] = []
    preds_raw: list[str] = []
    preds_num: list[float] = []
    truths_raw: list[str] = []
    truths_num: list[float] = []
    pred_all_num = True
    truth_all_num = True
    for row_i, row in enumerate(reader):
        if not row or pred_idx >= len(row):
            continue
        pv = row[pred_idx].strip()
        if not pv:
            continue
        ids.append(row[id_idx].strip() if (id_idx is not None and id_idx < len(row)) else str(row_i))
        preds_raw.append(pv)
        fp = _try_float(pv)
        if fp is None:
            pred_all_num = False
        else:
            preds_num.append(fp)
        if truth_idx is not None and truth_idx < len(row):
            tv = row[truth_idx].strip()
            truths_raw.append(tv)
            ft = _try_float(tv)
            if ft is None:
                truth_all_num = False
            else:
                truths_num.append(ft)
    if not preds_raw:
        return None
    has_truth = truth_idx is not None and len(truths_raw) == len(preds_raw)
    return {
        'n': len(preds_raw),
        'pred_col': cols[pred_idx],
        'truth_col': cols[truth_idx] if has_truth else None,
        'ids': ids,
        'preds_raw': preds_raw,
        'preds_num': preds_num if (pred_all_num and len(preds_num) == len(preds_raw)) else None,
        'truths_raw': truths_raw if has_truth else None,
        'truths_num': truths_num if (has_truth and truth_all_num and len(truths_num) == len(preds_raw)) else None,
        'sha256': sha,
    }


def _mcnemar_exact_two_sided(b: int, c: int) -> float:
    n = b + c
    if n <= 0:
        return 1.0
    if n <= 500:
        k_min = min(b, c)
        tail = sum(math.comb(n, k) for k in range(0, k_min + 1)) / (2 ** n)
        return min(1.0, 2.0 * tail)
    z = max(0.0, abs(b - c) - 1.0) / math.sqrt(n)
    return min(1.0, math.erfc(z / math.sqrt(2.0)))


def compute_candidate_uncertainty_and_diff(
    cand_oof_path: str | Path | None,
    best_oof_path: str | Path | None = None,
    *,
    dev_score: float | None = None,
    best_dev_score: float | None = None,
    metric_mode: str = 'max',
    metric_name: str | None = None,
) -> dict:
    """Compute zero-truth prediction disagreement + proportion-only i.i.d. SE lower bound (+ paired test when y_true present)."""
    if not cand_oof_path:
        return {'status': 'SKIPPED', 'reason': 'missing_path'}
    p_cand = Path(cand_oof_path)
    if p_cand.suffix.lower() != '.csv':
        return {'status': 'SKIPPED', 'reason': 'non_csv_oof'}
    t_cand = _read_oof_table(p_cand)
    if t_cand is None:
        return {'status': 'SKIPPED', 'reason': 'unreadable_or_oversize_csv'}

    n_samples = t_cand['n']
    approx_se = None
    if (
        _is_proportion_metric(metric_name)
        and isinstance(dev_score, (int, float))
        and 0.0 < float(dev_score) < 1.0
        and n_samples > 0
    ):
        approx_se = round(math.sqrt(float(dev_score) * (1.0 - float(dev_score)) / n_samples), 5)

    out: dict = {
        'status': 'OK',
        'n_samples': n_samples,
        'binomial_approx_se': approx_se,
    }
    if approx_se is not None:
        out['se_note'] = 'iid_binomial_lower_bound'
    if not best_oof_path or Path(best_oof_path).resolve() == p_cand.resolve():
        out['is_reference_best'] = True
        return out

    p_best = Path(best_oof_path)
    if p_best.suffix.lower() != '.csv':
        return out
    t_best = _read_oof_table(p_best)
    if t_best is None:
        return out

    # Align rows by ID if unique IDs match, else by row index when lengths match.
    pairs: list[tuple[int, int]] = []
    if len(set(t_cand['ids'])) == t_cand['n'] and len(set(t_best['ids'])) == t_best['n']:
        best_idx_map = {k: i for i, k in enumerate(t_best['ids'])}
        pairs = [(i, best_idx_map[k]) for i, k in enumerate(t_cand['ids']) if k in best_idx_map]
    elif t_cand['n'] == t_best['n']:
        pairs = [(i, i) for i in range(t_cand['n'])]
    if len(pairs) < 10:
        return out

    aligned_n = len(pairs)
    diff_count = 0
    abs_diffs: list[float] = []
    both_num = t_cand['preds_num'] is not None and t_best['preds_num'] is not None
    if both_num:
        c_num = t_cand['preds_num']
        b_num = t_best['preds_num']
        for ci, bi in pairs:
            d = abs(c_num[ci] - b_num[bi])
            abs_diffs.append(d)
            if d > 1e-6:
                diff_count += 1
    else:
        c_raw = t_cand['preds_raw']
        b_raw = t_best['preds_raw']
        for ci, bi in pairs:
            if c_raw[ci].lower() != b_raw[bi].lower():
                diff_count += 1

    diff_rate = round(diff_count / aligned_n, 5)
    out.update({
        'aligned_n': aligned_n,
        'diff_vs_best_count': diff_count,
        'diff_vs_best_rate': diff_rate,
    })
    if abs_diffs:
        out['pred_mad_vs_best'] = round(sum(abs_diffs) / aligned_n, 5)
    if isinstance(dev_score, (int, float)) and isinstance(best_dev_score, (int, float)):
        out['delta_dev'] = round(float(dev_score) - float(best_dev_score), 6)

    # Exact paired test ONLY when ground-truth column is explicitly present in both OOF CSVs.
    if t_cand['truths_raw'] is not None and t_best['truths_raw'] is not None:
        c_truth = t_cand['truths_raw']
        is_discrete = (not both_num) or (
            set(t_cand['preds_num']) <= {0.0, 1.0} and set(t_best['preds_num']) <= {0.0, 1.0}
        )
        if is_discrete:
            b_cnt = 0  # cand right, best wrong
            c_cnt = 0  # best right, cand wrong
            for ci, bi in pairs:
                y_str = c_truth[ci].lower()
                c_ok = t_cand['preds_raw'][ci].lower() == y_str
                b_ok = t_best['preds_raw'][bi].lower() == y_str
                if c_ok and not b_ok:
                    b_cnt += 1
                elif b_ok and not c_ok:
                    c_cnt += 1
            delta = (b_cnt - c_cnt) / aligned_n
            se_paired = math.sqrt(max(0.0, (b_cnt + c_cnt) - ((b_cnt - c_cnt) ** 2) / aligned_n)) / aligned_n
            pval = _mcnemar_exact_two_sided(b_cnt, c_cnt)
            mc_method = 'mcnemar_exact' if (b_cnt + c_cnt) <= 500 else 'mcnemar_normal_approx'
            out['paired_test'] = {
                'method': mc_method,
                'ci95_method': 'wald_paired',
                'b_cand_wins': b_cnt,
                'c_best_wins': c_cnt,
                'delta': round(delta, 5),
                'ci95': [round(delta - 1.96 * se_paired, 5), round(delta + 1.96 * se_paired, 5)],
                'p_value': round(pval, 5),
                'significant': bool(pval < 0.05),
            }
        elif t_cand['truths_num'] is not None:
            # Paired bootstrap on per-sample negative MAE gain (higher = candidate better)
            sign = 1.0 if metric_mode == 'max' else -1.0
            c_tnum = t_cand['truths_num']
            c_pnum = t_cand['preds_num']
            b_pnum = t_best['preds_num']
            # Improvement in error: best_err - cand_err (>0 means candidate has smaller error)
            diffs = [abs(b_pnum[bi] - c_tnum[ci]) - abs(c_pnum[ci] - c_tnum[ci]) for ci, bi in pairs]
            mean_d = sum(diffs) / aligned_n
            rng = random.Random(42)
            boots = []
            for _ in range(200):
                s = sum(diffs[rng.randrange(aligned_n)] for _ in range(aligned_n)) / aligned_n
                boots.append(s)
            boots.sort()
            lo, hi = boots[5], boots[194]
            out['paired_test'] = {
                'method': 'paired_bootstrap_mae_gain',
                'delta': round(mean_d * (1.0 if sign > 0 else 1.0), 5),
                'ci95': [round(lo, 5), round(hi, 5)],
                'significant': bool(lo > 0.0 or hi < 0.0),
            }
    return out


def compute_protocol_validity(points: list[tuple[str, float, float]], mode: str = 'max', *, min_pairs: int = 3) -> dict:
    """Assess whether local_dev ordering agrees with real external public_score.

    Each point is (candidate_id, local_dev, real_lb). Requires at least `min_pairs`
    non-tied pairs before classifying as predictive/non_predictive (returns `insufficient`
    below that threshold to avoid 1-pair noise on coarse LB scores).
    """
    sign = 1.0 if mode == 'max' else -1.0
    concordant = 0
    discordant = 0
    pairs_detail: list[dict] = []
    n = len(points)
    for i in range(n):
        id_i, dev_i, lb_i = points[i]
        for j in range(i + 1, n):
            id_j, dev_j, lb_j = points[j]
            d_dev = sign * (dev_i - dev_j)
            d_lb = sign * (lb_i - lb_j)
            if abs(d_dev) <= 1e-9 or abs(d_lb) <= 1e-9:
                continue
            ok = (d_dev * d_lb) > 0
            if ok:
                concordant += 1
            else:
                discordant += 1
            pairs_detail.append({
                'a': id_i, 'b': id_j, 'concordant': ok,
                'dev_a': round(dev_i, 6), 'dev_b': round(dev_j, 6),
                'lb_a': round(lb_i, 6), 'lb_b': round(lb_j, 6),
            })
    total = concordant + discordant
    if total == 0:
        status = 'unknown'
    elif total < max(1, int(min_pairs)):
        status = 'insufficient'
    elif concordant / total >= 0.5:
        status = 'predictive'
    else:
        status = 'non_predictive'
    return {
        'status': status,
        'concordant_pairs': concordant,
        'discordant_pairs': discordant,
        'total_pairs': total,
        'min_pairs': max(1, int(min_pairs)),
        'concordance': round(concordant / total, 4) if total else None,
        'pairs': pairs_detail[:10],
    }


class HardGatesPlugin(ControllerPlugin):
    """Pure diagnostic telemetry plugin: NO-OP streaks, file-exact CV/LB concordance, OOF/Test anomaly alerts."""

    name = 'diagnostics'

    def _max_noop(self) -> int:
        val = self.options.get('max_consecutive_noop', 2)
        return max(1, int(val))

    def _task_consecutive_noops(self, controller) -> dict[str, int]:
        """Count trailing consecutive [NO-OP] candidate registrations per task_id in memory (zero disk I/O)."""
        seen_shas: dict[str, str] = {}
        by_task: dict[str, list[bool]] = {}
        for idx, rec in enumerate(controller.state.get('candidates', [])):
            tid = rec.get('task_id')
            if not tid:
                continue
            rec_id = rec.get('id') or f'{tid}:{idx}'
            sha = rec.get('candidate_sha256')
            is_noop = False
            if sha:
                if sha in seen_shas:
                    is_noop = True
                else:
                    seen_shas[sha] = rec_id
            by_task.setdefault(tid, []).append(is_noop)
        streaks: dict[str, int] = {}
        for tid, flags in by_task.items():
            k = 0
            for is_noop in reversed(flags):
                if is_noop:
                    k += 1
                else:
                    break
            if k > 0:
                streaks[tid] = k
        return streaks

    def exhausted_tasks(self, controller) -> dict[str, int]:
        """Advisory map of tasks reaching >= max_consecutive_noop identical returns."""
        limit = self._max_noop()
        streaks = self._task_consecutive_noops(controller)
        return {tid: k for tid, k in streaks.items() if k >= limit}

    def protocol_validity(self, controller, ranking=None) -> dict:
        mode = ((controller.config.get('selection') or {}).get('mode')
                or (controller.config.get('task') or {}).get('metrics', {}).get('direction', 'max'))
        pts: list[tuple[str, float, float]] = []
        seen_ids: set[str] = set()
        if ranking is None and hasattr(controller, 'rank_candidates'):
            ranking = controller.rank_candidates()
        if isinstance(ranking, dict) and isinstance(ranking.get('scored'), list):
            for row in ranking['scored']:
                rec_id = row.get('id') or row.get('task_id') or ''
                if not rec_id or rec_id in seen_ids:
                    continue
                # Exclude file_match=False candidates (where local_dev and real_LB came from different files).
                if row.get('file_match') is False:
                    continue
                dev_val = row.get('dev_score')
                pub_val = row.get('public_score')
                if dev_val is not None and pub_val is not None:
                    pts.append((rec_id, float(dev_val), float(pub_val)))
                    seen_ids.add(rec_id)
        else:
            scores = controller._mid_public_score_map() if hasattr(controller, '_mid_public_score_map') else {}
            for rec in controller.state.get('candidates', []):
                rec_id = rec.get('id') or rec.get('task_id') or ''
                if rec_id in seen_ids:
                    continue
                dev_val, _ = controller._primary_score(rec.get('return') or {})
                pub_val = controller._candidate_public_score(rec.get('task_id', ''), rec_id, scores=scores)
                if dev_val is not None and pub_val is not None:
                    pts.append((rec_id, float(dev_val), float(pub_val)))
                    seen_ids.add(rec_id)
        return compute_protocol_validity(pts, mode=mode)

    def _audit_mid_scored_files(self, controller, ranking) -> None:
        """When a candidate's MID-scored file differs from the default audited file, run parity on that exact file once."""
        if not isinstance(ranking, dict) or not isinstance(ranking.get('scored'), list):
            return
        for row in ranking['scored']:
            if row.get('public_score') is None or row.get('file_match') is not False:
                continue
            rec = row.get('record')
            if not isinstance(rec, dict):
                continue
            scored_sha = (row.get('scored_sha256') or '').lower()
            parity = rec.get('parity') if isinstance(rec.get('parity'), dict) else {}
            if scored_sha and (parity.get('audited_sha256') or '').lower() == scored_sha:
                continue
            existing_sec = parity.get('scored_file_parity')
            if isinstance(existing_sec, dict) and scored_sha and (existing_sec.get('audited_sha256') or '').lower() == scored_sha:
                continue
            cand = ((rec.get('return') or {}).get('candidate') or {})
            oof_path = cand.get('path')
            default_deliv = cand.get('delivery_path') or oof_path
            scored_deliv = row.get('scored_delivery_path')
            scored_zip_member = row.get('scored_zip_member')
            if scored_deliv and Path(scored_deliv).is_file():
                sec = compute_oof_test_parity(oof_path, scored_deliv, submission_filename=row.get('scored_file'))
            elif scored_zip_member and default_deliv and Path(default_deliv).is_file():
                sec = compute_oof_test_parity(
                    oof_path, default_deliv,
                    submission_filename=row.get('scored_file'),
                    zip_member=scored_zip_member,
                )
            else:
                continue
            if not isinstance(rec.get('parity'), dict):
                rec['parity'] = {'status': 'SKIPPED', 'reason': 'default_not_audited'}
            rec['parity']['scored_file_parity'] = sec

    def _candidate_uncertainty_map(self, controller, ranking) -> dict[str, dict]:
        """Cached zero-truth disagreement + SE (+ paired test when y_true present) for CSV candidates."""
        if not isinstance(ranking, dict) or not isinstance(ranking.get('scored'), list):
            return {}
        mode = ranking.get('mode') or 'max'
        sign = 1.0 if mode == 'max' else -1.0
        csv_rows = []
        for row in ranking['scored']:
            cand = ((row.get('return') or {}).get('candidate') or {})
            oof_p = cand.get('path')
            if not oof_p or not str(oof_p).lower().endswith('.csv'):
                continue
            if row.get('dev_score') is None:
                continue
            p = Path(oof_p)
            if not p.is_file():
                continue
            csv_rows.append((row, p))
        if not csv_rows:
            return {}
        best_row, best_path = max(csv_rows, key=lambda item: sign * float(item[0]['dev_score']))
        best_id = best_row.get('id') or best_row.get('task_id') or ''
        best_dev = float(best_row['dev_score'])
        try:
            bst = best_path.stat()
            best_sig = (str(best_path.resolve()), bst.st_mtime_ns, bst.st_size)
        except OSError:
            return {}
        cache = getattr(self, '_uncertainty_cache', None)
        if cache is None:
            cache = {}
            self._uncertainty_cache = cache
        # Focus on top-8 by dev_score + latest 4 candidates so work stays bounded on huge runs.
        by_dev = sorted(csv_rows, key=lambda item: sign * float(item[0]['dev_score']), reverse=True)
        selected = []
        seen_ids = set()
        for item in by_dev[:8] + csv_rows[-4:]:
            cid = item[0].get('id') or item[0].get('task_id') or ''
            if cid and cid not in seen_ids:
                seen_ids.add(cid)
                selected.append(item)
        result: dict[str, dict] = {}
        metric_name = ranking.get('metric')
        for row, p in selected:
            cid = row.get('id') or row.get('task_id') or ''
            try:
                st = p.stat()
                ck = (cid, best_id, (str(p.resolve()), st.st_mtime_ns, st.st_size), best_sig, round(float(row['dev_score']), 6), round(best_dev, 6), metric_name)
            except OSError:
                continue
            if ck not in cache:
                cache[ck] = compute_candidate_uncertainty_and_diff(
                    p, best_path, dev_score=float(row['dev_score']), best_dev_score=best_dev,
                    metric_mode=mode, metric_name=metric_name,
                )
            u = cache[ck]
            if u.get('status') == 'OK':
                compact = {'n': u['n_samples'], 'ref_best': best_id}
                if u.get('binomial_approx_se') is not None:
                    compact['approx_se'] = u['binomial_approx_se']
                    if u.get('se_note'):
                        compact['se_note'] = u['se_note']
                if u.get('diff_vs_best_count') is not None:
                    compact['diff_vs_best'] = f"{u['diff_vs_best_count']}/{u['aligned_n']} ({u['diff_vs_best_rate']:.1%})"
                    compact['diff_count'] = u['diff_vs_best_count']
                    compact['diff_rate'] = u['diff_vs_best_rate']
                if u.get('delta_dev') is not None:
                    compact['delta_dev'] = u['delta_dev']
                if u.get('paired_test'):
                    compact['paired_test'] = u['paired_test']
                result[cid] = compact
        return result

    def summary(self, controller, ranking=None) -> dict:
        if ranking is None and hasattr(controller, 'rank_candidates'):
            ranking = controller.rank_candidates()
        self._audit_mid_scored_files(controller, ranking)
        streaks = self._task_consecutive_noops(controller)
        flagged = self.exhausted_tasks(controller)
        pv = self.protocol_validity(controller, ranking=ranking)
        uncertainty = self._candidate_uncertainty_map(controller, ranking)
        parity_alerts = []
        for rec in controller.state.get('candidates', []):
            p = rec.get('parity')
            if not isinstance(p, dict):
                continue
            if p.get('status') in ('WARN', 'FAIL'):
                parity_alerts.append({
                    'candidate_id': rec.get('id'),
                    'status': p.get('status'),
                    'audited_file': p.get('audited_file'),
                    'audited_zip_member': p.get('audited_zip_member'),
                    'issues': p.get('issues', []),
                })
            sec = p.get('scored_file_parity')
            if isinstance(sec, dict) and sec.get('status') in ('WARN', 'FAIL'):
                parity_alerts.append({
                    'candidate_id': rec.get('id'),
                    'scope': 'mid_scored_file',
                    'status': sec.get('status'),
                    'audited_file': sec.get('audited_file'),
                    'audited_zip_member': sec.get('audited_zip_member'),
                    'issues': sec.get('issues', []),
                })
        out = {
            'mode': 'diagnostic_only',
            'protocol_validity': pv,
            'noop_streaks': streaks,
            'noop_exhausted_tasks': flagged,
            'parity_alerts': parity_alerts[-10:],
        }
        if uncertainty:
            out['candidate_uncertainty'] = uncertainty
        return out

    def prompt_guidance(self, role, controller):
        if role == 'director':
            return (
                '客观过程诊断（diagnostics，仅作诊断参考，不强制熔断）：上下文提供 protocol_validity（仅按同文件配对计算本地CV与实测LB排序一致率，'
                '配对数<3输出insufficient）、parity_alerts（NaN/常数坍缩报FAIL、分布漂移报WARN，不单独用于候选排优）与 noop_streaks（连续重复提交计数）。'
            )
        return None

    def on_record_candidate(self, controller, tid, entry, result, candidate_record):
        cand = result.get('candidate') or {}
        sub_name = controller._submission_filename() if hasattr(controller, '_submission_filename') else None
        parity = compute_oof_test_parity(cand.get('path'), cand.get('delivery_path'), submission_filename=sub_name)
        candidate_record['parity'] = parity
        if parity.get('status') in ('WARN', 'FAIL'):
            controller.event('diagnostics.parity_alert', {
                'task_id': tid, 'candidate_id': candidate_record.get('id'), 'parity': parity,
            })

    def on_finish_return(self, controller, tid, entry, result):
        limit = self._max_noop()
        streaks = self._task_consecutive_noops(controller)
        k = streaks.get(tid, 0)
        entry['consecutive_noop_streak'] = k
        if k >= limit and not entry.get('noop_streak_reported'):
            entry['noop_streak_reported'] = True
            controller.event('diagnostics.noop_streak_detected', {
                'task_id': tid, 'consecutive_noop': k, 'threshold': limit,
            })

    def on_build_director_context(self, controller, context):
        context['diagnostics'] = self.summary(controller)

    def on_publish_live(self, controller, live_payload):
        live_payload['diagnostics'] = self.summary(controller)


DiagnosticsPlugin = HardGatesPlugin
